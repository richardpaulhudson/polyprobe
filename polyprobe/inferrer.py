# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from collections import defaultdict
from dataclasses import dataclass

import torch

from polyprobe.activations import ActivationStore, ActivationType
from polyprobe.document import DocumentPiece
from polyprobe.index_tuple_selectors.index_tuple_selector import IndexTupleSelector
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import PolyprobeLabelModel, PolyprobeModel
from polyprobe.poolers.pooler import Pooler
from polyprobe.probes.probe import Probe
from polyprobe.registry import PolyprobeRegistry
from polyprobe.util import get_activation_tuples_representation, get_probe_components

logger = logging.getLogger(__name__)


@dataclass
class Finding:
    """A match against some label.

    index_tuple: the LM indices that matched.
    strictest_met_threshold: the strictest met percentage threshold.
    """

    index_tuple: tuple[int, ...]
    strictest_met_threshold: int


@dataclass
class MergedFinding:
    """A combination of one or more Findings that are contiguous in all order dimensions.

    label: the found label
    order: specifies the direction of the labelled relationship with
        respect to training_token_idxs, e.g. order (0, 1) with training_token_idxs
        (4, 6) means that index 4 points to index 6; order (1, 0) with
        training_token_idxs (4, 6) means that index 6 points to index 4.
    piece: the document piece in which the label was inferred.
    activation_tuples: a list of (start, end) tuples with LM token indices for each dimension in *order*. Note
        that the numbering is end-inclusive.
    strictest_met_threshold: the strictest met percentage threshold.
    """

    label: str
    order: tuple[int, ...]
    piece: DocumentPiece
    activation_tuples: list[tuple[int, int]]
    strictest_met_threshold: int

    def __repr__(self) -> str:
        return f"{self.label}: {get_activation_tuples_representation(self.piece, self.activation_tuples, self.order)} (strictest met threshold: {self.strictest_met_threshold}%)"


def _strictest_met_threshold(
    logit: float,
    thresholds: dict[int, float],
) -> int:
    """Find the strictest threshold (with the lowest percentage but the highest logit) that the finding's logit equals or exceeds."""
    met_threshold_percents = [
        percent for percent, threshold in thresholds.items() if logit >= threshold
    ]

    if not met_threshold_percents:
        raise ValueError(f"Logit {logit} did not meet any threshold.")

    return min(met_threshold_percents)


def _conflate_subwords(findings: list[Finding]) -> list[tuple[int, int]]:
    """
    Given a list of findings from a '_subword' label model, returns a
        list of end-inclusive (start, end) activation tuples representing
        the found words.
    """
    pairs: list[tuple[int, int]] = []

    for finding in findings:
        if len(finding.index_tuple) != 2:
            raise ValueError("Subword index tuples must have arity 2.")

        start, end = finding.index_tuple
        if start + 1 == end:
            pairs.append((start, end))

    pairs.sort()
    activation_tuples: list[tuple[int, int]] = []

    for start, end in pairs:
        if activation_tuples and start <= activation_tuples[-1][1]:
            previous_start, previous_end = activation_tuples[-1]
            activation_tuples[-1] = (
                previous_start,
                max(previous_end, end),
            )
        else:
            activation_tuples.append((start, end))

    return activation_tuples


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


def _merge_findings(
    findings: list[Finding],
    label: str,
    order: tuple[int, ...],
    piece: DocumentPiece,
    merge_adjacent_findings: bool,
    word_activation_tuples: list[tuple[int, int]] | None,
) -> list[MergedFinding]:
    """
    If merge_adjacent_findings is *True*:
        merge findings that are identical in all dimensions except one, and
            adjacent in that dimension.

    If word_activation_tuples is set:
        expand the subwords in all findings dimensions to their containing words.

    findings: the Finding instances to merge.
    label: the found label
    order: specifies the direction of the labelled relationship with
        respect to training_token_idxs, e.g. order (0, 1) with training_token_idxs
        (4, 6) means that index 4 points to index 6; order (1, 0) with
        training_token_idxs (4, 6) means that index 6 points to index 4.
    piece: the document piece in which the label was inferred.
    word_activation_tuples: word activation tuples supplied by a '_subword' label model,
        or *None* if the model does not contain such a label model.
    """
    if len(findings) == 0:
        return []
    arity = len(findings[0].index_tuple)

    findings = sorted(findings, key=lambda finding: finding.index_tuple)

    for finding in findings:
        if len(finding.index_tuple) != arity:
            raise ValueError(
                f"Expected all findings to have arity {arity}, "
                f"but got {finding.index_tuple} with arity {len(finding.index_tuple)}"
            )

    merged_findings = [
        MergedFinding(
            label,
            order,
            piece,
            [(coord, coord) for coord in finding.index_tuple],
            finding.strictest_met_threshold,
        )
        for finding in findings
    ]

    if merge_adjacent_findings:
        # Repeatedly merge boxes that are identical in all dimensions except one,
        # and adjacent or overlapping in that dimension.
        changed = True

        while changed:
            changed = False

            for dim in range(arity):
                groups: dict[tuple[tuple[int, int], ...], list[MergedFinding]] = (
                    defaultdict(list)
                )

                for other in merged_findings:
                    key = tuple(
                        other.activation_tuples[:dim]
                        + other.activation_tuples[dim + 1 :]
                    )
                    groups[key].append(other)

                next_merged_findings: list[MergedFinding] = []

                for group in groups.values():
                    group = sorted(group, key=lambda cf: cf.activation_tuples[dim][0])

                    current = group[0]

                    for other in group[1:]:
                        current_start, current_end = current.activation_tuples[dim]
                        next_start, next_end = other.activation_tuples[dim]

                        if next_start <= current_end + 1:
                            current.activation_tuples[dim] = (
                                current_start,
                                max(current_end, next_end),
                            )
                            # we want the lowest strictest met threshold met anywhere in the finding
                            current.strictest_met_threshold = min(
                                current.strictest_met_threshold,
                                other.strictest_met_threshold,
                            )
                            changed = True
                        else:
                            next_merged_findings.append(current)
                            current = other

                    next_merged_findings.append(current)

                merged_findings = next_merged_findings

    # If there are word activation tuples supplied by a '_subword' label model,
    # extend each activation tuple in a merged finding that overlaps a word activation
    # tuple where there is no other activation tuple in the same merged finding that
    # overlaps the same word activation tuple.
    if word_activation_tuples:
        for merged_finding in merged_findings:
            for word_activation_tuple in word_activation_tuples:
                for dim in range(arity):
                    merged_finding_activation_tuple = merged_finding.activation_tuples[
                        dim
                    ]
                    if _overlaps(
                        merged_finding_activation_tuple, word_activation_tuple
                    ):
                        if any(
                            other_dim != dim
                            and _overlaps(other_tuple, word_activation_tuple)
                            for other_dim, other_tuple in enumerate(
                                merged_finding.activation_tuples
                            )
                        ):
                            continue

                        merged_finding.activation_tuples[dim] = (
                            min(
                                merged_finding_activation_tuple[0],
                                word_activation_tuple[0],
                            ),
                            max(
                                merged_finding_activation_tuple[1],
                                word_activation_tuple[1],
                            ),
                        )
                        break

    if word_activation_tuples:
        # Subword expansion can cause multiple token-level findings to collapse
        # on to the same word-level activation tuples. Deduplicate these, retaining
        # the strictest threshold met by any of the original findings.

        dedup_merged_findings: dict[tuple[tuple[int, int], ...], MergedFinding] = {}

        for merged_finding in merged_findings:
            key = tuple(merged_finding.activation_tuples)

            if key not in dedup_merged_findings:
                dedup_merged_findings[key] = merged_finding
            else:
                existing = dedup_merged_findings[key]
                existing.strictest_met_threshold = min(
                    existing.strictest_met_threshold,
                    merged_finding.strictest_met_threshold,
                )

        merged_findings = list(dedup_merged_findings.values())

    return merged_findings


class PolyprobeInferrer:
    """
    Uses a model to analyze one or more document pieces, assigning labels where the logits inferred by
    the respective label models exceed a specified recall threshold, specified as the logit above
    which the top %threshold of training data scored. Where adjacent tokens receive the same label,
    the findings are merged, i.e. if tokens 6 and 7 both take part in a labelled relationship with tokens 2 and 3,
    (6-7, 2-3) will be inferred.

    expand_subwords: *True* if subwords in results should be expanded to the words that contain them provided
        that other dimensions do not contain subwords with the same containing word; only has an effect if
        *model* contains a label model with label '_subword'; findings that become identical after expansion are
        deduplicated, retaining the strictest threshold met; *False* if label models with label '_subword' should
        be ignored.
    merge_adjacent_findings: *True* if findings should be merged that are identical in all dimensions except one,
        and adjacent in that dimension; *False* otherwise.
    """

    def __init__(
        self,
        registry: PolyprobeRegistry,
        lm_encoder: LMEncoder,
        model: PolyprobeModel,
        expand_subwords: bool,
        merge_adjacent_findings: bool,
        device: torch.device,
    ):
        self.lm_encoder = lm_encoder
        self.expand_subwords = expand_subwords
        self.merge_adjacent_findings = merge_adjacent_findings
        self.device = device
        # if there is a subword model, it must be at position 0
        self.label_models = model.label_models[:]
        self.label_models.sort(key=lambda lm: lm.label != "_subword")

        if len(self.label_models) > 1 and self.label_models[1].label == "_subword":
            raise ValueError("There may only be one subword label model in a model.")

        self.label_model_probes: list[Probe] = []
        self.label_model_poolers: list[Pooler] = []
        self.label_model_index_tuple_selectors: list[IndexTupleSelector] = []
        self.required_activation_types: set[ActivationType] = set()
        self.stop_at_layer = 0
        for label_model in self.label_models:
            probe_type = registry.get_probe_type(label_model.probe_name)
            probe_components = get_probe_components(
                registry, label_model.probe_component_names
            )
            probe = probe_type(
                probe_components,
                label_model.head_nums[: label_model.num_head_results_to_pool],
                model.head_infos,
                self.device,
                weights=label_model.weights[: label_model.num_head_results_to_pool, :],
                **label_model.probe_kwargs,
            )
            self.label_model_probes.append(probe)
            self.required_activation_types.update(probe.get_required_activation_types())
            self.stop_at_layer = max(
                self.stop_at_layer,
                label_model.get_stop_at_layer(self.lm_encoder.head_infos, True),
            )
            self.label_model_poolers.append(
                registry.get_pooler_type(label_model.pooler_name)(
                    **label_model.pooler_kwargs
                )
            )

            self.label_model_index_tuple_selectors.append(
                registry.get_index_tuple_selector_type(
                    label_model.index_tuple_selector_name
                )(**label_model.index_tuple_selector_kwargs)
            )

    @torch.inference_mode()
    def analyze(
        self,
        piece: DocumentPiece,
        recall_threshold_overrides: dict[str, int] | None,
    ) -> list[MergedFinding]:
        """
        piece: a document piece.
        recall_threshold_overrides: a dictionary from labels to thresholds. Each specified threshold must
            be a multiple of 5 up to 100; for example, a threshold of 30 means 'the logit above which the top
            30% of positive index tuples in the test split scored'. For labels for which no threshold is
            specified, the threshold is used where the best f1 score was obtained for the test split.
            These cutoffs determine only which findings are displayed for new sentences entered into the
            inference console; they do not affect probe training, model selection or reported average precision.
            For this purpose, the test split serves as a calibration set for a fourth, independently supplied set
            of data consisting of sentences entered ad hoc by the inference-console user. The dictionary may not
            specify labels for which there are no label models in the model.

        Returns a list of merged findings. If *self.expand_subword = True* and the model contains a label
            model with label '_subword', all subwords in each dimension of the merged finding list will be
            expanded to its containing word. Findings that become identical after expansion are deduplicated,
            retaining the strictest threshold met.
        """
        if len(piece.input_ids[0]) == 0:
            return []
        if recall_threshold_overrides is not None:
            supported_labels = {lm.label for lm in self.label_models}
            unsupported_overrides = {
                label
                for label in recall_threshold_overrides
                if label not in supported_labels
            }
            if unsupported_overrides:
                raise ValueError(
                    f"recall_threshold_overrides specifies at least one unsupported label: {unsupported_overrides}"
                )

        merged_findings_list: list[MergedFinding] = []

        activation_container = self.lm_encoder.encode(
            [piece],
            self.required_activation_types,
            self.stop_at_layer,
            None,
        )

        word_activation_tuples: list[tuple[int, int]] | None = None
        for label_model_idx, label_model in enumerate(self.label_models):
            if not self.expand_subwords and label_model.label == "_subword":
                continue

            probe = self.label_model_probes[label_model_idx]
            pooler = self.label_model_poolers[label_model_idx]
            index_tuple_selector = self.label_model_index_tuple_selectors[
                label_model_idx
            ]

            if (
                recall_threshold_overrides is not None
                and label_model.label in recall_threshold_overrides
            ):
                percent_threshold = recall_threshold_overrides[label_model.label]
            else:
                percent_threshold = None

            findings = self._analyze_label_model(
                piece,
                activation_container,
                label_model,
                probe,
                pooler,
                index_tuple_selector,
                percent_threshold,
            )

            if label_model.label == "_subword":
                word_activation_tuples = _conflate_subwords(findings)
            else:
                merged_findings_list.extend(
                    _merge_findings(
                        findings,
                        label_model.label,
                        label_model.order,
                        piece,
                        self.merge_adjacent_findings,
                        word_activation_tuples,
                    )
                )
        del activation_container
        return merged_findings_list

    def _analyze_label_model(
        self,
        piece: DocumentPiece,
        activation_container: ActivationStore,
        label_model: PolyprobeLabelModel,
        probe: Probe,
        pooler: Pooler,
        index_tuple_selector: IndexTupleSelector,
        percent_threshold: int | None,
    ) -> list[Finding]:
        thresholds = label_model.test_evaluation.threshold_by_recall_percent
        if percent_threshold is not None:
            if percent_threshold not in thresholds:
                raise ValueError(
                    f"Percent threshold {percent_threshold} is not available. Available percent threshold values are {thresholds.keys()}"
                )
            threshold = thresholds[percent_threshold]
        else:
            threshold = label_model.test_evaluation.threshold_at_best_f1

        index_tuples = index_tuple_selector.get_index_tuples(
            piece, len(label_model.order)
        )
        if index_tuples.shape[0] == 0:
            return []

        inputs = probe.build_input(activation_container, [index_tuples]).to(self.device)
        logits = probe(inputs)
        pooled_logits = pooler.reduce(
            logits, label_model.num_head_results_to_pool
        ).cpu()
        assert pooled_logits.shape[0] == index_tuples.shape[0]
        del inputs, logits
        truths = pooled_logits >= threshold

        finding_index_tuples = index_tuples[truths].tolist()

        finding_logits = pooled_logits[truths].tolist()
        findings = [
            Finding(
                tuple(it),
                _strictest_met_threshold(logit, thresholds),
            )
            for it, logit in zip(finding_index_tuples, finding_logits)
        ]
        return findings
