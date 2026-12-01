# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Any, cast

import torch
from torch import Tensor
from tqdm.auto import tqdm

from polyprobe.activations import ActivationStore, MemoryBackedActivationStore
from polyprobe.batching import BatchingMemoryException, BatchSizeManager
from polyprobe.config import RunConfig
from polyprobe.document import DocumentPiece
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import PolyprobeLabelEvaluation, PolyprobeLabelModel
from polyprobe.poolers.pooler import Pooler
from polyprobe.registry import PolyprobeRegistry
from polyprobe.scorers.scorer import Scorer
from polyprobe.util import (
    empty_cache,
    get_activation_tuples_representation,
    get_batch_end,
    get_index_tuple_boundaries,
    get_probe_components,
    get_probe_input_capacity,
    get_required_activation_types,
)

logger = logging.getLogger(__name__)


class LabelEvaluator:
    """
    Evaluates the performance of models during or after training.

    max_wrong_examples_to_return: the maximum number of positive and negative examples to show.
    """

    def __init__(
        self,
        registry: PolyprobeRegistry,
        lm_encoder: LMEncoder,
        run_config: RunConfig,
        probe_name: str,
        probe_kwargs: dict[str, Any],
        probe_component_names: list[str],
        maximum_tensor_mebibytes: int,
        device: torch.device,
    ):
        self.registry = registry
        self.lm_encoder = lm_encoder
        self.run_config = run_config
        self.maximum_tensor_mebibytes = maximum_tensor_mebibytes
        self.probe_type = registry.get_probe_type(probe_name)
        self.probe_kwargs = probe_kwargs
        self.probe_components = get_probe_components(registry, probe_component_names)
        for probe_component in self.probe_components:
            probe_component.check_lm_architecture(self.lm_encoder.architecture)
        self.required_activation_types = get_required_activation_types(
            self.probe_components
        )
        self.device = device

    @torch.inference_mode()
    def evaluate_heads(
        self,
        global_start_head: int,
        weights: Tensor,
        mbas: MemoryBackedActivationStore,
        eval_start_piece_idx: int,
        num_pieces: int,
        index_tuples_list: list[Tensor],
        truths_list: list[Tensor],
        batch_size: list[int],
        show_progress: bool,
    ) -> list[PolyprobeLabelEvaluation]:
        """Evaluates the performance of a list of potential models, one at each head, against a labelled list of document pieces
            and returns a label evaluation object for each head. The batch size is specified by the caller.

        global_start_head: the head at which to start evaluation. The head at which to end evaluation is derived from
            this parameter and from the shape of *weights*.
        weights: a (num_heads, probe dimension) weights tensor.
        mbas: a memory-backed activation store containing the activations gathered when the document pieces to evaluate were encoded.
        eval_start_piece_idx: the index within mbas where the evaluation pieces start.
        index_tuples_list: a list of index tuples, corresponding by index to *pieces*,
            specifying the index tuples for which to carry out inference for each piece.
        truths_list: the groundtruth truth values corresponding to *index_tuples_list*.
        batch_size: the [num_heads, num_index_tuples] batch size.
        show_progress: whether or not to display a tqdm progress bar.

        """
        if weights.shape[1] <= 1:
            raise ValueError("There must be more than one weight in each row.")
        head_nums = list(range(global_start_head, global_start_head + weights.shape[0]))
        head_batch_size = batch_size[0]
        truths, num_pos = self._get_truths_and_num_pos(truths_list)
        truths = truths.to(self.device)
        index_tuple_boundaries = get_index_tuple_boundaries(index_tuples_list)
        logits_list: list[Tensor] = []
        pieces_start = 0
        with tqdm(
            total=num_pieces,
            desc="Evaluating heads",
            unit="piece",
            leave=True,
            disable=not show_progress,
        ) as progress:
            while pieces_start < num_pieces:
                pieces_end = get_batch_end(
                    index_tuple_boundaries, batch_size[1], pieces_start
                )
                activation_store = mbas.read(
                    eval_start_piece_idx + pieces_start,
                    eval_start_piece_idx + pieces_end,
                )
                pieces_logits = self._get_logits(
                    activation_store,
                    index_tuples_list[pieces_start:pieces_end],
                    head_nums,
                    weights,
                    head_batch_size,
                )

                progress.update(pieces_end - pieces_start)
                logits_list.append(pieces_logits)
                del pieces_logits
                pieces_start = pieces_end
        del activation_store  # release handle on temporary file
        logits = torch.cat(logits_list, dim=1)
        # Sort each head row from highest predicted score to lowest.
        sorted_logits, sorted_idxs = torch.sort(logits, dim=1, descending=True)
        sorted_truths = truths[sorted_idxs]
        evaluations_list = self._evaluate_results(sorted_logits, sorted_truths, num_pos)
        for head_num, evaluation in zip(head_nums, evaluations_list):
            evaluation.head_nums = [head_num]
        return evaluations_list

    def evaluate_label_model_across_pooling_prefixes(
        self,
        label_model: PolyprobeLabelModel,
        scorer: Scorer,
        pieces: list[DocumentPiece],
        index_tuples_list: list[Tensor],
        truths_list: list[Tensor],
        show_progress: bool,
        progress_desc: str,
        mbas: MemoryBackedActivationStore | None = None,
        mbas_piece_start_idx: int | None = None,
    ) -> tuple[list[PolyprobeLabelEvaluation], list[PolyprobeLabelEvaluation]]:
        unpooled_evaluations, pooled_evaluations = cast(
            tuple[list[PolyprobeLabelEvaluation], list[PolyprobeLabelEvaluation]],
            self._evaluate_label_model(
                label_model,
                None,
                scorer,
                pieces,
                index_tuples_list,
                truths_list,
                show_progress,
                progress_desc,
                mbas,
                mbas_piece_start_idx,
            ),
        )
        for idx, evaluation in enumerate(unpooled_evaluations):
            evaluation.head_nums = [label_model.head_nums[idx]]
        for idx, evaluation in enumerate(pooled_evaluations):
            evaluation.head_nums = label_model.head_nums[: idx + 1]
        return unpooled_evaluations, pooled_evaluations

    def evaluate_label_model_at_selected_pooling(
        self,
        label_model: PolyprobeLabelModel,
        pieces: list[DocumentPiece],
        index_tuples_list: list[Tensor],
        truths_list: list[Tensor],
        show_progress: bool,
        progress_desc: str,
    ) -> PolyprobeLabelEvaluation:
        evaluation = cast(
            PolyprobeLabelEvaluation,
            self._evaluate_label_model(
                label_model,
                label_model.num_head_results_to_pool,
                None,
                pieces,
                index_tuples_list,
                truths_list,
                show_progress,
                progress_desc,
                None,
                None,
            ),
        )
        evaluation.head_nums = label_model.head_nums[
            : label_model.num_head_results_to_pool
        ]
        return evaluation

    @torch.inference_mode()
    def _evaluate_label_model(
        self,
        label_model: PolyprobeLabelModel,
        num_head_results: int | None,
        scorer: Scorer | None,
        pieces: list[DocumentPiece],
        index_tuples_list: list[Tensor],
        truths_list: list[Tensor],
        show_progress: bool,
        progress_desc: str,
        mbas: MemoryBackedActivationStore | None = None,
        mbas_piece_start_idx: int | None = None,
    ) -> (
        PolyprobeLabelEvaluation
        | tuple[list[PolyprobeLabelEvaluation], list[PolyprobeLabelEvaluation]]
    ):
        """
        Evaluates a label model against a labelled list of document pieces.

        label_model: the label model to evaluate.
        num_head_results: the number of head results to pool, or *None* if
            evaluations should be collected for all possible pooling sizes
            with the individual head models sorted in descending order by score.
        scorer: the scorer with which to compare results with different numbers
            of pooled head results, or *None* if *num_head_results* is set.
        pieces: the document pieces.
        index_tuples_list: a list of index tuples, corresponding by index to *pieces*,
            specifying the index tuples for which to carry out inference for each piece.
        truths_list: the groundtruth truth values corresponding to *index_tuples_list*.
        show_progress: whether or not to display a tqdm progress bar.
        progress_desc: the message to show at the beginning of any tqdm progress bar.
        mbas: optionally, a memory-backed activation store containing activations for *pieces*.
        mbas_piece_start_idx: optionally: the piece start index for *pieces* within *mbas*.


        Returns a label evaluation object, if *num_head_results* is set, otherwise two ordered
            lists of scored label evaluation objects, for unpooled and pooled results respectively.
        """
        if (mbas is None) != (mbas_piece_start_idx is None):
            raise ValueError(
                "mbas and mbas_piece_start_idx must be either both None or both not None."
            )
        if label_model.weights.shape[1] <= 1:
            raise ValueError("There must be more than one weight in each row.")
        if len(pieces) == 0:
            raise ValueError("No document pieces supplied to evaluate_label_model().")
        if (num_head_results is None) == (scorer is None):
            raise ValueError("Exactly one of num_head_results and scorer must be set.")
        if num_head_results is not None and num_head_results < 1:
            raise ValueError("num_head_results must be a positive integer.")
        if num_head_results is not None and num_head_results > label_model.num_heads:
            raise ValueError(
                f"num_head_results={num_head_results}, but the model only has "
                f"{label_model.num_heads} head results."
            )
        if num_head_results is None:
            num_heads_to_evaluate = min(
                label_model.num_heads,
                self.run_config.max_heads_to_pool,
            )
        else:
            num_heads_to_evaluate = num_head_results

        index_tuple_boundaries = get_index_tuple_boundaries(index_tuples_list)
        truths, num_pos = self._get_truths_and_num_pos(truths_list)
        num_index_tuples = truths.shape[0]
        pooler = self.registry.get_pooler_type(label_model.pooler_name)(
            **label_model.pooler_kwargs
        )
        num_pieces = len(pieces)
        end_layer = label_model.get_stop_at_layer(
            self.lm_encoder.head_infos, scorer is None
        )
        example_activation_store = self.lm_encoder.encode(
            pieces[:1],
            self.required_activation_types,
            end_layer,
            None,
        )
        probe_input_capacity = get_probe_input_capacity(
            example_activation_store,
            self.lm_encoder,
            self.probe_type,
            self.probe_kwargs,
            self.probe_components,
            self.maximum_tensor_mebibytes,
            self.device,
        )
        del example_activation_store
        if num_heads_to_evaluate > probe_input_capacity:
            index_tuple_batch_size = 1
            head_batch_size = probe_input_capacity
        else:
            head_batch_size = num_heads_to_evaluate
            index_tuple_batch_size = min(
                num_index_tuples,
                probe_input_capacity // head_batch_size,
            )

            if mbas is None:
                # if we are encoding the document pieces ourselves here, a batch can never contain more document
                # pieces than can be encoded at one time, so we cap the attempted index-tuple batch size at 1.5
                # times the mean number of index tuples per document piece since the only possible effect of a larger
                # batch size would be unnecessary OOMs as it reduces.
                index_tuples_per_document_piece = max(1, num_index_tuples // num_pieces)
                index_tuple_batch_size = min(
                    index_tuple_batch_size,
                    int(
                        self.run_config.initial_document_encoding_batch_size
                        * 1.5
                        * index_tuples_per_document_piece
                    ),
                )
        maximum_batch_size_to_attempt = [
            head_batch_size,
            index_tuple_batch_size,
        ]

        batch_size_manager = BatchSizeManager(
            [1, 0], ["heads", "index tuples"], self.device, "evaluation"
        )

        while True:
            try:
                with batch_size_manager.batch_size_to_attempt(
                    maximum_batch_size_to_attempt
                ) as attempted_batch_size:
                    return self._evaluate_label_model_attempt(
                        label_model,
                        num_heads_to_evaluate,
                        scorer,
                        end_layer,
                        attempted_batch_size,
                        pieces,
                        index_tuples_list,
                        index_tuple_boundaries,
                        truths,
                        num_pos,
                        mbas,
                        mbas_piece_start_idx,
                        pooler,
                        show_progress,
                        progress_desc,
                    )
            except BatchingMemoryException:
                continue

    def _get_truths_and_num_pos(self, truths_list: list[Tensor]) -> tuple[Tensor, int]:

        truths = torch.cat(truths_list).to(dtype=torch.float32)
        num_pos = int(truths.sum().item())
        if num_pos == 0:
            raise ValueError(
                "Cannot evaluate label ranking metrics with zero positive labels."
            )
        num_index_tuples = truths.shape[0]
        if num_pos == num_index_tuples:
            raise ValueError(
                "Cannot evaluate label ranking metrics with zero negative labels."
            )
        return truths, num_pos

    def _evaluate_label_model_attempt(
        self,
        label_model: PolyprobeLabelModel,
        num_heads_to_evaluate: int,
        scorer: Scorer | None,
        end_layer: int,
        attempted_batch_size: list[int],
        pieces: list[DocumentPiece],
        index_tuples_list: list[Tensor],
        index_tuple_boundaries: list[int],
        truths: Tensor,
        num_pos: int,
        mbas: MemoryBackedActivationStore | None,
        mbas_piece_start_idx: int | None,
        pooler: Pooler,
        show_progress: bool,
        progress_desc: str,
    ) -> (
        PolyprobeLabelEvaluation
        | tuple[list[PolyprobeLabelEvaluation], list[PolyprobeLabelEvaluation]]
    ):
        unpooled_logits_list: list[Tensor] = []
        pooled_logits_list: list[Tensor] = []
        head_batch_size, index_tuple_batch_size = attempted_batch_size
        with tqdm(
            total=len(pieces),
            desc=progress_desc,
            unit="piece",
            leave=True,
            disable=not show_progress,
        ) as progress:
            pieces_start = 0
            while pieces_start < len(pieces):
                pieces_end = get_batch_end(
                    index_tuple_boundaries,
                    index_tuple_batch_size,
                    pieces_start,
                    (
                        self.run_config.initial_document_encoding_batch_size
                        if mbas is None
                        else None
                    ),
                )
                if mbas is not None and mbas_piece_start_idx is not None:
                    activation_store = mbas.read(
                        mbas_piece_start_idx + pieces_start,
                        mbas_piece_start_idx + pieces_end,
                    )
                else:
                    activation_store = self.lm_encoder.encode(
                        pieces[pieces_start:pieces_end],
                        self.required_activation_types,
                        end_layer,
                        None,
                    )
                pieces_logits = self._get_logits(
                    activation_store,
                    index_tuples_list[pieces_start:pieces_end],
                    label_model.head_nums[:num_heads_to_evaluate],
                    label_model.weights[:num_heads_to_evaluate],
                    head_batch_size,
                )
                del activation_store  # release handle on temporary file
                if scorer is not None:
                    unpooled_logits_list.append(pieces_logits.cpu())
                    pooled_logits_list.append(
                        pooler.reduce_all_prefixes(pieces_logits).cpu()
                    )
                else:
                    pooled_logits_list.append(
                        pooler.reduce(pieces_logits, num_heads_to_evaluate)
                        .unsqueeze(dim=0)
                        .cpu()
                    )
                del pieces_logits
                progress.update(pieces_end - pieces_start)
                pieces_start = pieces_end
                empty_cache(self.device)

        if scorer is not None:
            unpooled_evaluations = self._generate_evaluations(
                unpooled_logits_list,
                truths,
                num_pos,
                index_tuples_list,
                pieces,
                label_model,
                scorer,
            )
            pooled_evaluations = self._generate_evaluations(
                pooled_logits_list,
                truths,
                num_pos,
                index_tuples_list,
                pieces,
                label_model,
                scorer,
            )
            return unpooled_evaluations, pooled_evaluations
        else:
            pooled_evaluations = self._generate_evaluations(
                pooled_logits_list,
                truths,
                num_pos,
                index_tuples_list,
                pieces,
                label_model,
                scorer,
            )
            return pooled_evaluations[0]

    def _generate_evaluations(
        self,
        logits_list: list[Tensor],
        truths: Tensor,
        num_pos: int,
        index_tuples_list: list[Tensor],
        pieces: list[DocumentPiece],
        label_model: PolyprobeLabelModel,
        scorer: Scorer | None,
    ) -> list[PolyprobeLabelEvaluation]:
        logits = torch.cat(logits_list, dim=1)
        truths = truths.to(logits.device)
        # Sort each head row from highest predicted score to lowest.
        sorted_logits, sorted_idxs = torch.sort(logits, dim=1, descending=True)
        sorted_truths = truths[sorted_idxs]
        evaluations = self._evaluate_results(sorted_logits, sorted_truths, num_pos)
        highest_scoring_non_labelled_log_lines, lowest_scoring_labelled_log_lines = (
            self._get_diagnostic_examples(
                pieces, index_tuples_list, sorted_truths, sorted_idxs, label_model.order
            )
        )
        for idx, evaluation in enumerate(evaluations):
            if scorer is not None:
                scorer.score_label_evaluation(evaluation)
            evaluation.highest_scoring_non_labelled_log_lines = (
                highest_scoring_non_labelled_log_lines[idx]
            )
            evaluation.lowest_scoring_labelled_log_lines = (
                lowest_scoring_labelled_log_lines[idx]
            )
        return evaluations

    def _get_logits(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        head_nums: list[int],
        weights: Tensor,
        head_batch_size: int,
    ) -> Tensor:
        """Return logits with shape [heads, index tuples]."""
        if not head_nums:
            raise ValueError("At least one head must be supplied.")
        if len(head_nums) != weights.shape[0]:
            raise ValueError(
                f"There are {len(head_nums)} head numbers, but weights has shape {weights.shape}."
            )
        if head_batch_size <= 0:
            raise ValueError(
                f"head_batch_size is {head_batch_size} but must be positive."
            )
        head_logits_chunks: list[Tensor] = []

        for start_head_idx in range(0, len(head_nums), head_batch_size):
            end_head_idx = min(
                len(head_nums),
                start_head_idx + head_batch_size,
            )

            probe = self.probe_type(
                self.probe_components,
                head_nums[start_head_idx:end_head_idx],
                self.lm_encoder.head_infos,
                self.device,
                weights=weights[start_head_idx:end_head_idx],
                **self.probe_kwargs,
            )

            batch_input = probe.build_input(
                activation_store,
                index_tuples_list,
            ).to(self.device)

            head_logits_chunks.append(probe(batch_input))
            del batch_input

        return torch.cat(head_logits_chunks, dim=0)

    @torch.inference_mode()
    def get_label_model_evaluation_log_lines(
        self,
        label_evaluation: PolyprobeLabelEvaluation,
    ) -> list[str]:

        log_lines: list[str] = []
        log_lines.extend(
            label_evaluation.get_overall_stats_log_lines(
                self.run_config.log_recall_percent_stats
            )
        )
        if self.run_config.log_incorrect_examples:
            log_lines.append("")
            log_lines.append("Highest scoring non-labelled:")
            log_lines.extend(label_evaluation.highest_scoring_non_labelled_log_lines)
            log_lines.append("")
            log_lines.append("Lowest scoring labelled:")
            log_lines.extend(label_evaluation.lowest_scoring_labelled_log_lines)
        return log_lines

    def _evaluate_results(
        self,
        sorted_logits: Tensor,
        sorted_truths: Tensor,
        num_pos: int,
    ) -> list[PolyprobeLabelEvaluation]:
        """
        Evaluates the performance at one or more heads.

        sorted_logits: (heads, index tuples): the logits returned for all head/index tuple combinations, in reverse order.
        sorted_truths: (heads, truths): the truths values corresponding to *sorted_logits*.
        num_pos: the number of positive truth values.
        """
        num_heads, num_index_tuples = sorted_truths.shape
        device = sorted_logits.device
        tp_at_k = torch.cumsum(sorted_truths, dim=1)

        predicted_positive_at_k = torch.arange(
            1,
            num_index_tuples + 1,
            device=device,
            dtype=tp_at_k.dtype,
        ).unsqueeze(0)

        precision_at_k = tp_at_k / predicted_positive_at_k
        recall_at_k = tp_at_k / num_pos
        # F1@k = 2TP / (predicted positives + actual positives)
        # Equivalent to 2TP / (2TP + FP + FN)
        f1_at_k = (2 * tp_at_k) / (predicted_positive_at_k + num_pos)

        # Avoid choosing thresholds that split tied scores.
        is_valid_threshold = torch.ones_like(sorted_logits, dtype=torch.bool)
        is_valid_threshold[:, :-1] = sorted_logits[:, :-1] != sorted_logits[:, 1:]

        f1_at_k = f1_at_k.masked_fill(~is_valid_threshold, -1.0)
        best_f1s, best_ks = f1_at_k.max(dim=1)
        row_ids = torch.arange(num_heads, device=device)
        thresholds_at_best_f1 = sorted_logits[row_ids, best_ks]
        precisions_at_best_f1 = precision_at_k[row_ids, best_ks]
        recalls_at_best_f1 = recall_at_k[row_ids, best_ks]
        best_f1_rank_fractions = (best_ks + 1) / num_index_tuples

        # roc_auc and normalized_median_positive_rank_score are both 1.0
        # in the best possible case and 0.0 in the worst possible case.
        positions = torch.arange(num_index_tuples, device=device).expand(num_heads, -1)

        # Boundaries of equal-score groups
        group_starts = torch.ones_like(sorted_logits, dtype=torch.bool)
        group_starts[:, 1:] = sorted_logits[:, 1:] != sorted_logits[:, :-1]
        group_ends = is_valid_threshold

        # For each element, find the start of its tie group
        tie_starts = torch.where(group_starts, positions, 0)
        tie_starts = torch.cummax(tie_starts, dim=1).values

        # For each element, find the end of its tie group
        tie_ends = torch.where(group_ends, positions, num_index_tuples - 1)
        tie_ends = torch.flip(
            torch.cummin(torch.flip(tie_ends, dims=[1]), dim=1).values,
            dims=[1],
        )

        # Average Precision.
        #
        # Compute only at distinct score thresholds, making AP invariant to the
        # arbitrary ordering of examples within tied-score groups.
        tp_before = torch.cat(
            [
                torch.zeros(
                    num_heads,
                    1,
                    device=device,
                    dtype=tp_at_k.dtype,
                ),
                tp_at_k[:, :-1],
            ],
            dim=1,
        )

        tp_before_group = torch.gather(tp_before, 1, tie_starts)

        positives_in_group = torch.where(
            group_ends,
            tp_at_k - tp_before_group,
            torch.zeros_like(tp_at_k),
        )

        average_precisions = (
            (positives_in_group * precision_at_k).sum(dim=1) / num_pos
        ).tolist()

        # Use average ranks so results are invariant to ordering within score ties.
        avg_descending_ranks = (tie_starts + tie_ends).to(torch.float32) / 2 + 1
        avg_ascending_ranks = num_index_tuples + 1 - avg_descending_ranks

        # ROC AUC via Mann-Whitney U.
        pos_rank_sums = (avg_ascending_ranks * sorted_truths).sum(dim=1)

        num_neg = num_index_tuples - num_pos

        mann_whitney_u = pos_rank_sums - num_pos * (num_pos + 1) / 2

        roc_aucs = (mann_whitney_u / (num_pos * num_neg)).tolist()

        # Median positive rank.
        lower_middle = (num_pos + 1) // 2
        upper_middle = (num_pos + 2) // 2

        middle_targets = (
            torch.tensor(
                [lower_middle, upper_middle],
                device=device,
                dtype=tp_at_k.dtype,
            )
            .unsqueeze(0)
            .expand(num_heads, -1)
        )

        middle_positive_idxs = torch.searchsorted(
            tp_at_k,
            middle_targets.contiguous(),
        )

        middle_ranks = torch.gather(
            avg_descending_ranks,
            1,
            middle_positive_idxs,
        )

        median_positive_ranks = middle_ranks.mean(dim=1)

        best_median_positive_rank = (num_pos + 1) / 2

        normalized_median_positive_rank_scores = 1.0 - (
            (median_positive_ranks - best_median_positive_rank) / num_neg
        )

        recall_percents = torch.arange(
            5,
            101,
            5,
            device=device,
        )
        # Exact integer ceil(percent * num_pos / 100).
        target_tps = (recall_percents * num_pos + 99) // 100

        target_tps_2d = target_tps.unsqueeze(0).expand(num_heads, -1).contiguous()

        k_idxs_at_recall = torch.searchsorted(
            tp_at_k,
            target_tps_2d,
        )

        # A threshold must include the entire tied-score group.
        k_idxs_at_recall = torch.gather(tie_ends, 1, k_idxs_at_recall)

        row_ids_2d = row_ids.unsqueeze(1)

        thresholds_at_recall = sorted_logits[row_ids_2d, k_idxs_at_recall]
        # [num_heads, num_recall_targets]
        thresholds_at_recall_list = thresholds_at_recall.tolist()

        rank_fractions_at_recall = (
            k_idxs_at_recall.to(tp_at_k.dtype) + 1
        ) / num_index_tuples
        rank_fractions_at_recall_list = rank_fractions_at_recall.tolist()

        actual_tps_at_recall = tp_at_k[row_ids_2d, k_idxs_at_recall]

        precisions_at_recall = actual_tps_at_recall / (
            k_idxs_at_recall.to(tp_at_k.dtype) + 1
        )
        precisions_at_recall_list = precisions_at_recall.tolist()

        best_f1s_list = best_f1s.tolist()
        precisions_at_best_f1_list = precisions_at_best_f1.tolist()
        recalls_at_best_f1_list = recalls_at_best_f1.tolist()
        best_f1_rank_fractions_list = best_f1_rank_fractions.tolist()
        normalized_median_positive_rank_scores_list = (
            normalized_median_positive_rank_scores.tolist()
        )
        thresholds_at_best_f1_list = thresholds_at_best_f1.tolist()

        evaluations_list: list[PolyprobeLabelEvaluation] = []
        recall_percents_list = recall_percents.tolist()
        for local_head_idx in range(num_heads):
            threshold_by_recall_percent = {
                percent: threshold
                for percent, threshold in zip(
                    recall_percents_list,
                    thresholds_at_recall_list[local_head_idx],
                )
            }

            rank_fraction_by_recall_percent = {
                percent: rank_fraction
                for percent, rank_fraction in zip(
                    recall_percents_list,
                    rank_fractions_at_recall_list[local_head_idx],
                )
            }
            precision_by_recall_percent = {
                percent: precision
                for percent, precision in zip(
                    recall_percents_list,
                    precisions_at_recall_list[local_head_idx],
                )
            }

            evaluations_list.append(
                PolyprobeLabelEvaluation(
                    num_index_tuples=num_index_tuples,
                    num_positive_index_tuples=num_pos,
                    roc_auc=roc_aucs[local_head_idx],
                    normalized_median_positive_rank_score=normalized_median_positive_rank_scores_list[
                        local_head_idx
                    ],
                    average_precision=average_precisions[local_head_idx],
                    best_f1=best_f1s_list[local_head_idx],
                    precision_at_best_f1=precisions_at_best_f1_list[local_head_idx],
                    recall_at_best_f1=recalls_at_best_f1_list[local_head_idx],
                    best_f1_rank_fraction=best_f1_rank_fractions_list[local_head_idx],
                    threshold_at_best_f1=thresholds_at_best_f1_list[local_head_idx],
                    threshold_by_recall_percent=threshold_by_recall_percent,
                    rank_fraction_by_recall_percent=rank_fraction_by_recall_percent,
                    precision_by_recall_percent=precision_by_recall_percent,
                )
            )
        return evaluations_list

    def _get_diagnostic_examples(
        self,
        pieces: list[DocumentPiece],
        index_tuples_list: list[Tensor],
        sorted_truths: Tensor,
        sorted_idxs: Tensor,
        order: tuple[int, ...],
    ) -> tuple[
        list[list[str]],
        list[list[str]],
    ]:
        """
        Return diagnostic examples for each evaluated model or pooling prefix.

        Each row of sorted_truths and sorted_idxs represents one evaluated model.
        For each row, returns log lines detailing the highest-scoring negative examples
        and the lowest-scoring positive examples.
        """
        if sorted_truths.ndim != 2 or sorted_idxs.ndim != 2:
            raise ValueError(
                "sorted_truths and sorted_idxs must both be two-dimensional."
            )

        if sorted_truths.shape != sorted_idxs.shape:
            raise ValueError(
                "sorted_truths and sorted_idxs must have the same shape, "
                f"but got {tuple(sorted_truths.shape)} and "
                f"{tuple(sorted_idxs.shape)}."
            )

        num_evaluations, num_index_tuples = sorted_truths.shape

        pair_refs: list[tuple[DocumentPiece, tuple[int, ...]]] = [
            (piece, tuple(int(i) for i in index_tuple))
            for piece, index_tuples in zip(pieces, index_tuples_list)
            for index_tuple in index_tuples
        ]

        if len(pair_refs) != num_index_tuples:
            raise ValueError(
                f"Expected {num_index_tuples} pair refs, but got {len(pair_refs)}. "
                f"len(pieces)={len(pieces)}, "
                f"len(index_tuples_list)={len(index_tuples_list)}"
            )

        max_examples = self.run_config.max_wrong_examples_to_return

        if max_examples == 0:
            return (
                [[] for _ in range(num_evaluations)],
                [[] for _ in range(num_evaluations)],
            )

        # Every row contains the same truth values, only in a different order.
        num_pos = int(sorted_truths[0].sum().item())
        num_neg = num_index_tuples - num_pos

        num_positive_examples = min(max_examples, num_pos)
        num_negative_examples = min(max_examples, num_neg)

        positions = (
            torch.arange(
                num_index_tuples,
                device=sorted_truths.device,
            )
            .unsqueeze(0)
            .expand(num_evaluations, -1)
        )

        # Highest-scoring negatives are the negative examples occurring at the
        # earliest positions in each score-sorted row.
        negative_positions = positions.masked_fill(
            sorted_truths != 0,
            num_index_tuples,
        )
        highest_negative_positions = negative_positions.topk(
            num_negative_examples,
            dim=1,
            largest=False,
            sorted=True,
        ).values
        highest_negative_idxs = torch.gather(
            sorted_idxs,
            dim=1,
            index=highest_negative_positions,
        )

        # Lowest-scoring positives are the positive examples occurring at the
        # latest positions in each score-sorted row.
        positive_positions = positions.masked_fill(
            sorted_truths != 1,
            -1,
        )
        lowest_positive_positions = positive_positions.topk(
            num_positive_examples,
            dim=1,
            largest=True,
            sorted=True,
        ).values
        lowest_positive_idxs = torch.gather(
            sorted_idxs,
            dim=1,
            index=lowest_positive_positions,
        )

        highest_negative_idxs_list = highest_negative_idxs.cpu().tolist()
        lowest_positive_idxs_list = lowest_positive_idxs.cpu().tolist()

        highest_scoring_non_labelled_log_lines = [
            self._get_example_reprs(
                [pair_refs[idx] for idx in row],
                order,
            )
            for row in highest_negative_idxs_list
        ]

        lowest_scoring_labelled_log_lines = [
            self._get_example_reprs(
                [pair_refs[idx] for idx in row],
                order,
            )
            for row in lowest_positive_idxs_list
        ]

        return (
            highest_scoring_non_labelled_log_lines,
            lowest_scoring_labelled_log_lines,
        )

    def _get_example_reprs(
        self,
        examples: list[tuple[DocumentPiece, tuple[int, ...]]],
        order: tuple[int, ...],
    ) -> list[str]:
        example_reprs: list[str] = []
        for piece, index_tuple in examples:
            activation_tuples = [(index, index) for index in index_tuple]
            example_reprs.append(
                f"({piece.identifier}) {piece.text}: {get_activation_tuples_representation(piece, activation_tuples, order)}"
            )
        return example_reprs
