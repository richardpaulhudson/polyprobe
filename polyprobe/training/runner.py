# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import tempfile
from pathlib import Path
from statistics import mean, stdev
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm.auto import tqdm as Tqdm

from polyprobe.activations import ActivationStore, MemoryBackedActivationStore
from polyprobe.batching import BatchingMemoryException, BatchSizeManager
from polyprobe.config import RunConfig
from polyprobe.document import DocumentPiece
from polyprobe.evaluation import LabelEvaluator
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import (
    DatasetSourceUsage,
    PolyprobeLabelEvaluation,
    PolyprobeLabelModel,
    PolyprobeModel,
)
from polyprobe.registry import PolyprobeRegistry
from polyprobe.training.config import TrainingConfig, TrainingDatasetSourceConfig
from polyprobe.training.training_data import (
    HeadModelDataWrapper,
    LabelModelTrainingData,
    TrainingDatasetGroup,
)
from polyprobe.util import (
    describe_head_index,
    empty_cache,
    get_batch_end,
    get_config_dict_log_lines,
    get_index_of_first_head_on_or_above_layer,
    get_index_tuple_boundaries,
    get_label_model_description_log_lines,
    get_probe_components,
    get_probe_input_capacity,
    get_required_activation_types,
    plot_label_model_evaluation_curves,
)

logger = logging.getLogger(__name__)


class PolyprobeTrainingRunner:
    """Executes a training run."""

    def __init__(
        self,
        description: str | None,
        temp_dir: Path | None,
        registry: PolyprobeRegistry,
        lm_encoder: LMEncoder,
        run_config: RunConfig,
        training_config: TrainingConfig,
        training_dataset_source_config: TrainingDatasetSourceConfig,
        plots_dir: Path | None,
        maximum_tensor_mebibytes: int,
        end_layer: int,
        device: torch.device,
    ):
        self.registry = registry
        self.lm_encoder = lm_encoder
        self.head_infos = lm_encoder.head_infos
        self.run_config = run_config
        self.training_config = training_config
        self.training_dataset_source_config = training_dataset_source_config
        self.plots_dir = plots_dir
        self.maximum_tensor_mebibytes = maximum_tensor_mebibytes
        self.end_layer = end_layer
        self.device = device
        self.temp_dir = temp_dir
        self.probe_type = registry.get_probe_type(self.training_config.probe_name)
        self.probe_component_names = list(self.training_config.probe_component_names)
        self.probe_components = get_probe_components(
            registry, self.probe_component_names
        )
        for pc in self.probe_components:
            pc.check_lm_architecture(self.lm_encoder.architecture)
        self.required_activation_types = get_required_activation_types(
            self.probe_components
        )
        self.index_tuple_selector = registry.get_index_tuple_selector_type(
            self.training_config.index_tuple_selector_name
        )(**self.training_config.index_tuple_selector_kwargs)
        self.pooler = registry.get_pooler_type(self.training_config.pooler_name)(
            **self.training_config.pooler_kwargs
        )
        self.truther = registry.get_truther_type(self.training_config.truther_name)(
            **self.training_config.truther_kwargs
        )
        self.scorer = registry.get_scorer_type(self.training_config.scorer_name)(
            **self.training_config.scorer_kwargs
        )
        self.label_evaluator = LabelEvaluator(
            self.registry,
            self.lm_encoder,
            self.run_config,
            self.training_config.probe_name,
            self.training_config.probe_kwargs,
            self.probe_component_names,
            self.maximum_tensor_mebibytes,
            self.device,
        )
        self.description = description
        logger.info(f"Using LM {self.lm_encoder.lm_name}")
        self.dataset_source = registry.get_dataset_source_type(
            self.training_dataset_source_config.dataset_source_name
        )(
            lm_encoder,
            self.run_config.seed,
            self.training_dataset_source_config.dataset_source_kwargs,
        )
        log_lines: list[str] = []
        log_lines.extend(get_config_dict_log_lines("Run config", self.run_config))
        log_lines.extend(
            get_config_dict_log_lines(
                "Training dataset source config", self.training_dataset_source_config
            )
        )
        log_lines.extend(
            get_config_dict_log_lines("Training config", self.training_config)
        )
        for log_line in log_lines:
            logger.info(log_line)

    def train(
        self,
    ) -> PolyprobeModel | None:
        """
        Returns a model, or *None* if none of the specified labels occurred sufficiently often in the corpus to allow training.
        """
        start_head = get_index_of_first_head_on_or_above_layer(
            self.head_infos, self.training_config.start_layer, is_end=False
        )
        end_head = get_index_of_first_head_on_or_above_layer(
            self.head_infos, self.end_layer, is_end=True
        )
        if end_head - start_head < 1:
            raise ValueError(
                f"No heads found between layer {self.training_config.start_layer} and {self.end_layer}."
            )

        training_dataset_group = self.dataset_source.get_document_piece_splits(
            self.training_dataset_source_config
        )

        example_activation_store = self._get_example_activation_store(
            training_dataset_group
        )

        with MemoryBackedActivationStore(
            example_activation_store, training_dataset_group.all_pieces, self.temp_dir
        ) as mbas:
            self._encode_pieces(mbas, training_dataset_group.all_pieces)
            probe_input_capacity = get_probe_input_capacity(
                mbas.read(0, 1),
                self.lm_encoder,
                self.probe_type,
                self.training_config.probe_kwargs,
                self.probe_components,
                self.maximum_tensor_mebibytes,
                self.device,
            )

            labels_and_orders = self._get_sorted_labels_and_orders(
                training_dataset_group
            )
            label_models: list[PolyprobeLabelModel] = []
            for label, order in labels_and_orders:
                self.truther.check_label_and_order(label, order)
                logger.info(f"Training label {label} with order {order}")
                label_model_training_data = LabelModelTrainingData(
                    self.index_tuple_selector,
                    self.truther,
                    training_dataset_group,
                    label,
                    order,
                )

                if (
                    label_model_training_data.train.num_pos_labels
                    < self.training_config.min_pos_labels
                ):
                    logger.info(
                        f"Skipping as only {label_model_training_data.train.num_pos_labels} positive label(s) found, min_pos_labels={self.training_config.min_pos_labels}"
                    )
                    continue

                if not self._all_splits_have_pos_and_neg(label_model_training_data):
                    continue

                label_model = self._train_label_and_order(
                    label,
                    order,
                    probe_input_capacity,
                    mbas,
                    label_model_training_data,
                    start_head,
                    end_head,
                )
                label_models.append(label_model)

        if not label_models:
            return None
        else:
            return PolyprobeModel(
                lm_name=self.lm_encoder.lm_name,
                head_infos=self.head_infos,
                label_models=label_models,
                description=self.description,
            )

    def _encode_pieces(
        self, mbas: MemoryBackedActivationStore, pieces: list[DocumentPiece]
    ) -> None:
        encoding_batch_size_manager = BatchSizeManager(
            [0], ["document pieces"], self.device, "encoding"
        )
        while True:
            try:
                with encoding_batch_size_manager.batch_size_to_attempt(
                    [self.run_config.initial_document_encoding_batch_size]
                ) as attempted_encoding_batch_size:
                    piece_iter = Tqdm(
                        pieces,
                        desc="Encoding documents",
                        unit="piece",
                        leave=False,
                        disable=not self.run_config.show_progress,
                    )
                    for pieces_start_idx in range(
                        0, len(pieces), attempted_encoding_batch_size[0]
                    ):
                        pieces_end_idx = min(
                            len(pieces),
                            pieces_start_idx + attempted_encoding_batch_size[0],
                        )
                        activation_store = self.lm_encoder.encode(
                            pieces[pieces_start_idx:pieces_end_idx],
                            self.required_activation_types,
                            self.end_layer,
                            piece_iter,
                        )
                        mbas.write(activation_store, pieces_start_idx, pieces_end_idx)
                return
            except BatchingMemoryException:
                continue

    def _all_splits_have_pos_and_neg(
        self, label_model_training_data: LabelModelTrainingData
    ) -> bool:
        for split_name, split in label_model_training_data.splits.items():
            num_total = sum(t.numel() for t in split.truths_list)
            if split.num_pos_labels == num_total:
                logger.info(
                    f"Skipping as all index tuples in {split_name} are positive."
                )
                return False
            if split.num_pos_labels == 0:
                logger.info(
                    f"Skipping as all index tuples in {split_name} are negative."
                )
                return False
        return True

    def _train_label_and_order(
        self,
        label: str,
        order: tuple[int, ...],
        probe_input_capacity: int,
        mbas: MemoryBackedActivationStore,
        label_model_training_data: LabelModelTrainingData,
        start_head: int,
        end_head: int,
    ) -> PolyprobeLabelModel:

        batch_size_manager = BatchSizeManager(
            [0, 1],
            ["heads", "index tuples"],
            self.device,
            "training",
            reduce_factor=0.95,
        )
        num_train_index_tuples = sum(
            it.shape[0] for it in label_model_training_data.train.index_tuples_list
        )
        num_heads = end_head - start_head
        index_tuple_boundaries = get_index_tuple_boundaries(
            label_model_training_data.train.index_tuples_list
        )
        if num_train_index_tuples > probe_input_capacity:
            head_batch_size = 1
            index_tuple_batch_size = probe_input_capacity
        else:
            index_tuple_batch_size = num_train_index_tuples
            head_batch_size = min(
                num_heads,
                probe_input_capacity // index_tuple_batch_size,
            )
        maximum_batch_size_to_attempt = [
            head_batch_size,
            index_tuple_batch_size,
        ]
        while True:
            try:
                with batch_size_manager.batch_size_to_attempt(
                    maximum_batch_size_to_attempt
                ) as attempted_batch_size:
                    head_model_data_wrappers: list[HeadModelDataWrapper] = []
                    for batch_start_head in range(
                        start_head, end_head, attempted_batch_size[0]
                    ):
                        batch_end_head = min(
                            end_head, batch_start_head + attempted_batch_size[0]
                        )
                        this_batch_head_model_data_wrappers = self._train_label_batch(
                            mbas,
                            label_model_training_data,
                            batch_start_head,
                            batch_end_head,
                            index_tuple_boundaries,
                            attempted_batch_size,
                        )
                        head_model_data_wrappers.extend(
                            this_batch_head_model_data_wrappers
                        )
                        empty_cache(self.device)
                        if (
                            self.run_config.specified_maximum_tensor_mebibytes
                            is not None
                            and self.device.type == "cuda"
                            and batch_start_head == start_head
                            and batch_end_head != end_head
                            and not batch_size_manager.has_failed
                        ):
                            logger.warning(
                                f"Training worked straight away with maximum tensor memory {self.maximum_tensor_mebibytes}MiB. "
                                "Normally the aim is for the maximum tensor memory to be slightly higher than the available GPU capacity so the optimum tensor memory "
                                "can be found by gradual reduction following successive OOMs. It may be that the available GPU is not being used optimally. "
                                "Consider rerunning and specifying a higher value of maximum_tensor_mebibytes."
                            )
                if all(
                    hmdw.evaluations_without_improvement
                    == self.training_config.max_evaluations_without_improvement
                    for hmdw in head_model_data_wrappers
                ):
                    mean_epochs = mean(
                        [hmdw.evaluation.epoch for hmdw in head_model_data_wrappers]
                    )
                    logger.info(f"Mean epoch of best evaluation: {mean_epochs:.2f}")
                head_model_data_wrappers.sort(
                    key=lambda hmdw: hmdw.evaluation.score,
                    reverse=True,
                )
                head_nums = [
                    hmdw.evaluation.head_num for hmdw in head_model_data_wrappers
                ]

                weights = torch.stack(
                    [hmdw.weights for hmdw in head_model_data_wrappers]
                ).cpu()
                head_evaluations_list = [
                    hmdw.evaluation for hmdw in head_model_data_wrappers
                ]

                if weights.shape[0] != len(head_evaluations_list):
                    raise ValueError(
                        f"Weights shape {weights.shape[0]} does not correspond to {len(head_evaluations_list)} evaluations."
                    )
                self._log_head_evaluation(head_evaluations_list)

                with torch.inference_mode():
                    logger.info("")
                    logger.info(
                        f"Generating and evaluating label model with pooler {self.training_config.pooler_name}"
                    )
                    label_model = PolyprobeLabelModel(
                        label,
                        order,
                        self.training_config.probe_name,
                        self.training_config.probe_kwargs,
                        self.probe_component_names,
                        self.training_config.pooler_name,
                        self.training_config.pooler_kwargs,
                        self.training_config.index_tuple_selector_name,
                        self.training_config.index_tuple_selector_kwargs,
                        self.training_config.scorer_name,
                        self.training_config.scorer_kwargs,
                        self.training_config.truther_name,
                        self.training_config.truther_kwargs,
                        head_nums,
                        weights,
                        self.training_dataset_source_config.get_dataset_descriptions(),
                        # set in _evaluate_pooling_and_add_results_to_label_model()
                        test_evaluation=None,  # type: ignore[arg-type]
                    )
                    self._evaluate_pooling_and_add_results_to_label_model(
                        label_model, label_model_training_data, mbas
                    )
                    if self.plots_dir is not None:
                        plot_label_model_evaluation_curves(
                            self.plots_dir,
                            label_model,
                            self.head_infos,
                            self.description,
                            self.scorer.get_score_label(),
                        )
                    return label_model
            except BatchingMemoryException:
                continue

    def _train_label_batch(
        self,
        mbas: MemoryBackedActivationStore,
        label_model_training_data: LabelModelTrainingData,
        batch_start_head: int,
        batch_end_head: int,
        index_tuple_boundaries: list[int],
        batch_size: list[int],
    ) -> list[HeadModelDataWrapper]:

        index_tuple_batch_size = batch_size[1]
        if index_tuple_batch_size <= 0:
            raise ValueError("index_tuple_batch_size must be greater than zero")

        this_batch_probe = self.probe_type(
            self.probe_components,
            (batch_start_head, batch_end_head),
            self.head_infos,
            self.device,
            seed=self.run_config.seed,
            **self.training_config.probe_kwargs,
        )

        # required so the probe generates weights to supply to the optimizer
        example_activation_store = mbas.read(0, 1)
        example_input = this_batch_probe.build_input(
            example_activation_store,
            label_model_training_data.train.index_tuples_list[0:1],
        )
        del example_activation_store, example_input

        with tempfile.TemporaryDirectory(
            prefix="polyprobe-inputs-",
            dir=self.temp_dir,
        ) as inputs_temp_dir:

            document_piece_batch_starts_to_mmaps: dict[int, Tensor] = {}

            document_piece_batch_inputs: Tensor | None = None
            document_piece_batch_truths: Tensor | None = None

            try:
                head_model_data_wrappers: list[HeadModelDataWrapper] = []

                inputs_temp_dir_path = Path(inputs_temp_dir)

                if index_tuple_boundaries[-1] > index_tuple_batch_size:
                    logger.warning(
                        "Because all training index tuples do not fit in one batch, "
                        "the inputs have to be moved from CPU to GPU batch by batch "
                        "within each epoch, which will lead to increased training time. "
                        "Each batch will also trigger a separate "
                        "optimizer step, so training results may differ substantially "
                        "from single-batch training."
                    )

                optimizer = torch.optim.AdamW(
                    this_batch_probe.parameters(),
                    lr=self.training_config.learning_rate,
                    weight_decay=self.training_config.weight_decay,
                )

                if batch_end_head - batch_start_head == 1:
                    batch_repr = (
                        "Probing head "
                        f"{describe_head_index(batch_start_head, self.head_infos)}"
                    )
                else:
                    batch_repr = (
                        "Probing heads "
                        f"{describe_head_index(batch_start_head, self.head_infos)}"
                        f"-{describe_head_index(batch_end_head - 1, self.head_infos)}"
                    )

                logger.info(batch_repr)
                epoch_iter = Tqdm(
                    range(self.training_config.max_epochs),
                    desc=batch_repr,
                    unit="epoch",
                    leave=False,
                    disable=not self.run_config.show_progress,
                )

                # Tracking the current batch in GPU enables it to be reused across epochs
                # without reloading when the whole corpus fits in a single batch.
                inputs_in_gpu_document_piece_batch_start: int | None = None

                eval_repr = ""
                min_unimproved_evals = 0
                for epoch in epoch_iter:

                    epoch_loss_sum = 0.0
                    epoch_loss_element_count = 0
                    document_piece_batch_start = 0
                    while document_piece_batch_start < len(
                        label_model_training_data.train.pieces
                    ):

                        document_piece_batch_end = min(
                            len(label_model_training_data.train.pieces),
                            get_batch_end(
                                index_tuple_boundaries,
                                index_tuple_batch_size,
                                document_piece_batch_start,
                            ),
                        )

                        optimizer.zero_grad(set_to_none=True)

                        with torch.no_grad():
                            if (
                                inputs_in_gpu_document_piece_batch_start
                                != document_piece_batch_start
                            ):
                                # Release the previous GPU batch before allocating the next one.
                                document_piece_batch_inputs = None
                                document_piece_batch_truths = None

                                if (
                                    document_piece_batch_start
                                    in document_piece_batch_starts_to_mmaps
                                ):
                                    document_piece_batch_inputs_cpu = (
                                        document_piece_batch_starts_to_mmaps[
                                            document_piece_batch_start
                                        ]
                                    )
                                else:
                                    document_piece_batch_filepath = (
                                        inputs_temp_dir_path
                                        / f"batch-{document_piece_batch_start:012d}.pt"
                                    )

                                    document_piece_batch_activation_store = mbas.read(
                                        document_piece_batch_start,
                                        document_piece_batch_end,
                                    )
                                    document_piece_batch_inputs_cpu = (
                                        this_batch_probe.build_input(
                                            document_piece_batch_activation_store,
                                            label_model_training_data.train.index_tuples_list[
                                                document_piece_batch_start:document_piece_batch_end
                                            ],
                                        )
                                        .detach()
                                        .cpu()
                                    )
                                    del document_piece_batch_activation_store  # release handle on temporary file

                                    incomplete_filepath = (
                                        document_piece_batch_filepath.with_suffix(
                                            ".pt.incomplete"
                                        )
                                    )
                                    torch.save(
                                        document_piece_batch_inputs_cpu,
                                        incomplete_filepath,
                                    )
                                    os.replace(
                                        incomplete_filepath,
                                        document_piece_batch_filepath,
                                    )

                                    del document_piece_batch_inputs_cpu

                                    document_piece_batch_inputs_cpu = torch.load(
                                        document_piece_batch_filepath,
                                        map_location="cpu",
                                        weights_only=True,
                                        mmap=True,
                                    )
                                    document_piece_batch_starts_to_mmaps[
                                        document_piece_batch_start
                                    ] = document_piece_batch_inputs_cpu

                                num_heads = batch_end_head - batch_start_head

                                if document_piece_batch_inputs_cpu.ndim != 3:
                                    raise RuntimeError(
                                        f"Expected inputs with shape [heads, index tuples, features], "
                                        f"but got {tuple(document_piece_batch_inputs_cpu.shape)}"
                                    )

                                if (
                                    document_piece_batch_inputs_cpu.shape[0]
                                    != num_heads
                                ):
                                    raise RuntimeError(
                                        f"Expected {num_heads} input heads, "
                                        f"but got {document_piece_batch_inputs_cpu.shape[0]}"
                                    )

                                document_piece_batch_truths_cpu = torch.cat(
                                    label_model_training_data.train.truths_list[
                                        document_piece_batch_start:document_piece_batch_end
                                    ],
                                    dim=0,
                                )

                                if document_piece_batch_truths_cpu.numel() == 0:
                                    document_piece_batch_start = (
                                        document_piece_batch_end
                                    )
                                    continue

                                document_piece_batch_inputs = (
                                    document_piece_batch_inputs_cpu.to(
                                        self.device, dtype=torch.float32
                                    )
                                )
                                # Probe optimisation is intentionally performed in float32 even when
                                # LM activations were produced at lower precision, because logistic
                                # regression and simple feed-forward networks train poorly with
                                # lower precisions.
                                del document_piece_batch_inputs_cpu
                                inputs_in_gpu_document_piece_batch_start = (
                                    document_piece_batch_start
                                )
                                document_piece_batch_truths = (
                                    document_piece_batch_truths_cpu.to(
                                        self.device, dtype=torch.float32
                                    )
                                    .unsqueeze(0)
                                    .expand(batch_end_head - batch_start_head, -1)
                                )

                                if (
                                    document_piece_batch_inputs.shape[1]
                                    != document_piece_batch_truths.shape[1]
                                ):
                                    raise RuntimeError(
                                        f"Inputs contain {document_piece_batch_inputs.shape[1]} index tuples, "
                                        f"but the truths describe {document_piece_batch_truths.shape[1]}"
                                    )

                            assert document_piece_batch_inputs is not None
                            assert document_piece_batch_truths is not None

                        document_piece_batch_logits = this_batch_probe(
                            document_piece_batch_inputs
                        )

                        if (
                            document_piece_batch_logits.shape
                            != document_piece_batch_truths.shape
                        ):
                            raise RuntimeError(
                                f"Logits and truths have different shapes: "
                                f"logits={tuple(document_piece_batch_logits.shape)}, "
                                f"truths={tuple(document_piece_batch_truths.shape)}"
                            )

                        element_losses = F.binary_cross_entropy_with_logits(
                            document_piece_batch_logits,
                            document_piece_batch_truths,
                            reduction="none",
                        )
                        # Mean over pairs independently for each head; then combine the
                        # independent head objectives without averaging across heads.
                        loss = element_losses.mean(dim=1).sum()

                        epoch_loss_sum += element_losses.detach().sum().item()
                        epoch_loss_element_count += element_losses.numel()

                        loss.backward()  # type: ignore[no-untyped-call]
                        optimizer.step()

                        del (
                            document_piece_batch_logits,
                            element_losses,
                            loss,
                        )
                        document_piece_batch_start = document_piece_batch_end

                    if epoch_loss_element_count == 0:
                        raise RuntimeError("No training pairs were processed")
                    epoch_loss = epoch_loss_sum / epoch_loss_element_count
                    if (
                        epoch != 0
                        and epoch % self.training_config.evaluate_every_n_epochs == 0
                    ) or epoch == self.training_config.max_epochs - 1:
                        document_piece_batch_inputs = None
                        document_piece_batch_truths = None
                        inputs_in_gpu_document_piece_batch_start = None
                        with torch.inference_mode():
                            weights = cast(Tensor, this_batch_probe.weights).detach()
                            head_evaluations = self.label_evaluator.evaluate_heads(
                                batch_start_head,
                                weights,
                                mbas,
                                len(label_model_training_data.train.pieces),
                                len(label_model_training_data.dev.pieces),
                                label_model_training_data.dev.index_tuples_list,
                                label_model_training_data.dev.truths_list,
                                batch_size,
                                False,
                            )
                            for evaluation in head_evaluations:
                                evaluation.epoch = epoch
                                self.scorer.score_label_evaluation(evaluation)
                            if len(head_model_data_wrappers) == 0:
                                head_model_data_wrappers = [
                                    HeadModelDataWrapper(
                                        evaluation, 0, weights[idx].cpu().clone()
                                    )
                                    for idx, evaluation in enumerate(head_evaluations)
                                ]
                            else:
                                self._track_improvements(
                                    head_evaluations,
                                    weights,
                                    head_model_data_wrappers,
                                )
                            if (
                                min(
                                    hmdw.evaluations_without_improvement
                                    for hmdw in head_model_data_wrappers
                                )
                                >= self.training_config.max_evaluations_without_improvement
                            ):
                                logger.info(
                                    f"No significant improvement at any head after {self.training_config.max_evaluations_without_improvement} "
                                    f"consecutive evaluations, stopping training at epoch {epoch}"
                                )
                                break
                        best_head_model_data_wrapper = max(
                            head_model_data_wrappers,
                            key=lambda hmdw: hmdw.evaluation.score,
                        )
                        eval_repr = (
                            best_head_model_data_wrapper.evaluation.get_short_repr()
                        )
                        min_unimproved_evals = min(
                            hmdw.evaluations_without_improvement
                            for hmdw in head_model_data_wrappers
                        )
                    epoch_iter.set_postfix(
                        loss=f"{epoch_loss:.6f}",
                        best_eval=eval_repr,
                        min_unimproved_evals=min_unimproved_evals,
                    )
                else:
                    logger.warning(
                        f"Reached max_epochs={self.training_config.max_epochs} before all "
                        "heads met the early-stopping criterion; using the best dev "
                        "checkpoint observed for each head."
                    )
            finally:
                document_piece_batch_inputs = None
                document_piece_batch_truths = None
                document_piece_batch_starts_to_mmaps.clear()

        best_head_model_data_wrapper = max(
            head_model_data_wrappers, key=lambda hmdw: hmdw.evaluation.score
        )
        logger.info("Per-head evaluations (best is starred):")
        for hmdw in head_model_data_wrappers:
            evaluation = hmdw.evaluation
            logger.info(
                f"{'*' if hmdw is best_head_model_data_wrapper else ''}"
                f"{describe_head_index(evaluation.head_num, self.head_infos)}: "
                f"({evaluation.get_short_repr()}), "
                f"best checkpoint at epoch {evaluation.epoch}"
            )
        return head_model_data_wrappers

    def _get_sorted_labels_and_orders(
        self, training_dataset_group: TrainingDatasetGroup
    ) -> list[tuple[str, tuple[int, ...]]]:
        labels_and_orders = sorted(
            training_dataset_group.train.assigned_training_labels_and_orders,
            key=lambda item: (item[0], item[1]),
        )
        if "_subword" in self.training_dataset_source_config.labels:
            labels_and_orders.append(("_subword", (0, 1)))
        return labels_and_orders

    def _track_improvements(
        self,
        head_evaluations: list[PolyprobeLabelEvaluation],
        weights: Tensor,
        head_model_data_wrappers: list[HeadModelDataWrapper],
    ) -> None:
        for idx, head_evaluation in enumerate(head_evaluations):
            head_model_data_wrapper = head_model_data_wrappers[idx]
            if (
                head_model_data_wrapper.evaluations_without_improvement
                >= self.training_config.max_evaluations_without_improvement
            ):
                continue
            new_score = head_evaluation.score
            if (
                new_score
                > head_model_data_wrapper.evaluation.score
                + self.training_config.min_evaluation_delta
            ):
                head_model_data_wrapper.evaluations_without_improvement = 0
            else:
                head_model_data_wrapper.evaluations_without_improvement += 1

            if new_score > head_model_data_wrapper.evaluation.score:
                head_model_data_wrapper.evaluation = head_evaluation
                head_model_data_wrapper.weights = weights[idx].cpu().clone()
                logger.debug(
                    f"Score for head {describe_head_index(head_evaluation.head_num, self.head_infos)} increased to {head_evaluation.score}"
                )

    def _get_example_activation_store(
        self, training_dataset_group: TrainingDatasetGroup
    ) -> ActivationStore:
        example_document_piece = training_dataset_group.train.pieces[0]
        return self.lm_encoder.encode(
            [example_document_piece],
            self.required_activation_types,
            self.end_layer,
            None,
        )

    def _log_head_evaluation(
        self, head_evaluations_list: list[PolyprobeLabelEvaluation]
    ) -> None:
        log_lines: list[str] = [""]
        log_lines.append("Highest scoring heads:")
        for head_position in range(
            min(
                self.training_config.num_heads_to_log,
                len(head_evaluations_list),
            )
        ):
            this_head_evaluation = head_evaluations_list[head_position]
            log_lines.append(
                f"Pos {head_position}: head {describe_head_index(this_head_evaluation.head_num, self.head_infos)}, stopped at epoch {this_head_evaluation.epoch}:"
            )
            log_lines.extend(
                this_head_evaluation.get_overall_stats_log_lines(
                    self.run_config.log_recall_percent_stats
                )
            )
            log_lines.append("")
        log_lines.append("Lowest scoring head:")
        this_head_evaluation = head_evaluations_list[-1]
        log_lines.append(
            f"Head {describe_head_index(this_head_evaluation.head_num, self.head_infos)}, stopped at epoch {this_head_evaluation.epoch}:"
        )
        log_lines.extend(
            this_head_evaluation.get_overall_stats_log_lines(
                self.run_config.log_recall_percent_stats
            )
        )
        log_lines.append("")
        all_scores = [e.score for e in head_evaluations_list]

        score_label = self.scorer.get_score_label()
        if len(all_scores) >= 2:
            average = self.scorer.format_score(mean(all_scores))
            sd = self.scorer.format_score(stdev(all_scores))
            log_lines.append(
                f"Mean {score_label} score across all heads: {average}; standard deviation: {sd}"
            )
        else:
            log_lines.append("Not reporting averages as there is only one score.")
        log_lines.append("")
        for log_line in log_lines:
            logger.info(log_line)

    def _evaluate_pooling_and_add_results_to_label_model(
        self,
        label_model: PolyprobeLabelModel,
        label_model_training_data: LabelModelTrainingData,
        mbas: MemoryBackedActivationStore,
    ) -> None:
        mbas_start_piece_idx = 0
        usage: DatasetSourceUsage
        usages_to_pooled_evaluations: dict[
            DatasetSourceUsage, list[PolyprobeLabelEvaluation]
        ] = {}
        for usage in ("train", "dev", "test"):
            dataset = getattr(label_model_training_data, usage)
            unpooled_evaluations, pooled_evaluations = (
                self.label_evaluator.evaluate_label_model_across_pooling_prefixes(
                    label_model,
                    self.scorer,
                    dataset.pieces,
                    dataset.index_tuples_list,
                    dataset.truths_list,
                    self.run_config.show_progress,
                    f"Evaluating {usage} data",
                    mbas,
                    mbas_start_piece_idx,
                )
            )
            usages_to_pooled_evaluations[usage] = pooled_evaluations
            label_model.unpooled_evaluation_scores[usage] = [
                e.score for e in unpooled_evaluations
            ]
            label_model.pooled_evaluation_scores[usage] = [
                e.score for e in pooled_evaluations
            ]
            label_model.num_positive_index_tuples[usage] = pooled_evaluations[
                0
            ].num_positive_index_tuples
            label_model.positive_prevalences[usage] = pooled_evaluations[
                0
            ].positive_prevalence
            if usage == "dev":
                label_model.num_head_results_to_pool = max(
                    range(1, len(pooled_evaluations) + 1),
                    key=lambda i: pooled_evaluations[i - 1].score,
                )
            elif usage == "test":
                label_model.test_evaluation = pooled_evaluations[
                    label_model.num_head_results_to_pool - 1
                ]
            mbas_start_piece_idx += len(dataset.pieces)
        log_lines: list[str] = []
        log_lines.extend(
            get_label_model_description_log_lines(label_model, self.head_infos)
        )
        for usage in ("train", "dev", "test"):
            log_lines.append(f"Evaluation for {usage} document pieces:")
            evaluation = usages_to_pooled_evaluations[usage][
                label_model.num_head_results_to_pool - 1
            ]
            log_lines.extend(
                self.label_evaluator.get_label_model_evaluation_log_lines(
                    evaluation,
                )
            )
            log_lines.append("")
        for log_line in log_lines:
            logger.info(log_line)
