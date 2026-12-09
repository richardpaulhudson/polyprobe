# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from torch import Tensor

DatasetSourceUsage = Literal["train", "dev", "test"]


@dataclass
class PolyprobeLabelEvaluation:
    """The evaluation results of a head or pooled collection of heads.

    num_index_tuples: the number of index tuples in the groundtruth (positive and negative).
    num_positive_index_tuples: the number of positive index tuples in the groundtruth.
    best_f1: the best f1 result achieved, expressed as a float between 0 and 1.
    precision_at_best_f1: the precision component of the best f1 result achieved, expressed as a float between 0 and 1.
    recall_at_best_f1: the recall component of the best f1 result achieved, expressed as a float between 0 and 1.
    best_f1_rank_fraction: the fraction of all index tuples predicted positive at the threshold where best_f1 is achieved.
    roc_auc: ordering all index tuples by logit, a score expressing the extent to which positive-labelled index tuples score more highly
        or less highly than negative-labelled ones. 1.0 and 0.0 are perfect separations with the positive-labelled index tuples scoring respectively
        higher or lower than the negative-labelled index tuples; a random model would be expected to yield values around 0.5. The score is based
        on the mean fraction of positive-labelled index tuples.
    normalized_median_positive_rank_score: ordering all index tuples by logit, a score expressing the extent to which positive-labelled index tuples score more highly
        or less highly than negative-labelled ones. 1.0 and 0.0 are perfect separations with the positive-labelled index tuples scoring respectively
        higher or lower than the negative-labelled index tuples; a random model would be expected to yield values around slightly above 0.5. The score is based
        on the median rank of positive-labelled index tuples, averaging the two middle ranks when their count is even.
    average_precision: a score summarizing the precision-recall curve. It is the weighted average of precision values achieved as more positive-labelled
        index tuples are retrieved, with each precision weighted by the corresponding increase in recall. 1.0 is perfect, and higher values are better.
    threshold_at_best_f1: the logit value at which the best f1 result is achieved.
    threshold_by_recall_percent: a dictionary from percentage values (all multiples of 5 up to 100) to the logit values where this percentage of the document
        pairs that are positive in the groundtruth emerge with a greater to or equal than logit value.
    rank_fraction_by_recall_percent: a dictionary from percentage values (all multiples of 5 up to 100) to the proportions of all index tuples that have
        to be retrieved to retrieve this proportion of index tuples that are positive in the groundtruth.
    precision_by_recall_percent: a dictionary from percentage values (all multiples of 5 up to 100) to the precisions achieved at the thresholds where
        this proportion of index tuples that are positive in the groundtruth are retrieved.
    head_nums: the number of the head or heads that were evaluated.
    epoch: the epoch at which training stopped, where the evaluation was generated for a single head during training, otherwise -1.
    score: the score assigned to the evaluation, where a higher score indicates better predictive capability. -1.0 indicates that no score has yet been set or that
        the evaluation is not being used in a train/dev context.
    diagnostic_log_lines: example sentences grouped by label status and score rank.
    """

    num_index_tuples: int
    num_positive_index_tuples: int
    best_f1: float
    precision_at_best_f1: float
    recall_at_best_f1: float
    best_f1_rank_fraction: float
    roc_auc: float
    normalized_median_positive_rank_score: float
    average_precision: float
    threshold_at_best_f1: float
    threshold_by_recall_percent: dict[int, float]
    rank_fraction_by_recall_percent: dict[int, float]
    precision_by_recall_percent: dict[int, float]
    head_nums: list[int] = field(default_factory=list)
    epoch: int = -1
    score: float = -1.0
    diagnostic_log_lines: dict[str, list[str]] = field(default_factory=dict)

    def get_short_repr(self) -> str:
        return f"AP: {self.average_precision * 100:.2f}%; ROC-AUC: {self.roc_auc:.4f}; best f1: {self.best_f1 * 100:.2f}%"

    def get_overall_stats_log_lines(self, log_recall_percent_stats: bool) -> list[str]:
        """
        log_recall_percent_stats: *True* if detailed stats on the rank fraction and precision at each available recall percent value are required, otherwise *False*.
        """
        log_lines: list[str] = []
        log_lines.append(
            f"Best f1: {self.best_f1 * 100:.2f}%; precision at best f1: {self.precision_at_best_f1 * 100:.2f}%; recall at best f1: {self.recall_at_best_f1 * 100:.2f}%; rank fraction at best f1: {self.best_f1_rank_fraction * 100:.2f}%"
        )
        log_lines.append(
            f"Average precision: {self.average_precision * 100:.2f}%; ROC-AUC: {self.roc_auc:.4f}; normalized median positive rank score: {self.normalized_median_positive_rank_score:.4f}; num positive index tuples: {self.num_positive_index_tuples}; positive prevalence: {self.positive_prevalence * 100:.2f}%"
        )
        if log_recall_percent_stats:
            log_lines.append(
                f'Rank fractions at recall percentages: {"; ".join(f"{r}%: {100 * rf:6.2f}%" for r, rf in self.rank_fraction_by_recall_percent.items())}'
            )
            log_lines.append(
                f'Precisions at recall percentages:     {"; ".join(f"{r}%: {100 * p:6.2f}%" for r, p in self.precision_by_recall_percent.items())}'
            )
        return log_lines

    def get_stats_log_line_for_recall_threshold(self, recall_percent: int) -> str:
        """Returns the most important statistics for a specific threshold specified by the caller.

        recall_percent: an integer multiple of 5 between 5 and 100.
        """
        if recall_percent not in self.threshold_by_recall_percent:
            raise ValueError(
                f"There is no threshold for recall percent {recall_percent}. There are available thresholds for recall percent values {self.threshold_by_recall_percent.keys()}"
            )
        precision = self.precision_by_recall_percent[recall_percent]
        return f"specified recall threshold: {recall_percent}%; evaluated precision: {precision * 100:.2f}%; num positive index tuples: {self.num_positive_index_tuples}; positive prevalence: {self.positive_prevalence * 100:.2f}%"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolyprobeLabelEvaluation":
        diagnostics = data.get("diagnostic_log_lines")
        if diagnostics is None:
            # Older models stored just the two most error-prone groups.
            diagnostics = {
                name: data[key]
                for name, key in (
                    (
                        "Highest scoring non-labelled",
                        "highest_scoring_non_labelled_log_lines",
                    ),
                    ("Lowest scoring labelled", "lowest_scoring_labelled_log_lines"),
                )
                if data.get(key)
            }
        return cls(
            num_index_tuples=data["num_index_tuples"],
            num_positive_index_tuples=data["num_positive_index_tuples"],
            best_f1=data["best_f1"],
            precision_at_best_f1=data["precision_at_best_f1"],
            recall_at_best_f1=data["recall_at_best_f1"],
            best_f1_rank_fraction=data["best_f1_rank_fraction"],
            roc_auc=data["roc_auc"],
            normalized_median_positive_rank_score=data[
                "normalized_median_positive_rank_score"
            ],
            average_precision=data["average_precision"],
            threshold_at_best_f1=data["threshold_at_best_f1"],
            threshold_by_recall_percent=data["threshold_by_recall_percent"],
            rank_fraction_by_recall_percent=data["rank_fraction_by_recall_percent"],
            precision_by_recall_percent=data["precision_by_recall_percent"],
            head_nums=data["head_nums"],
            epoch=data["epoch"],
            score=data["score"],
            diagnostic_log_lines=diagnostics,
        )

    @property
    def head_num(self) -> int:
        if len(self.head_nums) != 1:
            raise ValueError(
                "head_num() may only be called where an evaluation declares a single head number, "
                "which is normally when it refers to a single head result rather than a pooled result."
            )
        return self.head_nums[0]

    @property
    def positive_prevalence(self) -> float:
        return self.num_positive_index_tuples / self.num_index_tuples


@dataclass
class PolyprobeLabelModel:
    """
    A model for a single label/order combination.

    label: the found label
    order: specifies the direction of the labelled relationship with
        respect to training_token_idxs, e.g. order (0, 1) with training_token_idxs
        (4, 6) means that index 4 points to index 6; order (1, 0) with
        training_token_idxs (4, 6) means that index 6 points to index 4.
    probe_name, probe_component_names, pooler_name, index_tuple_selector_name,
        scorer_name, truther_name: the names of the registered objects to use. If any of
        these objects are external (code registered outside the library and used when the
        model was trained), they must be re-registered to enable inference.
    probe_kwargs, pooler_kwargs, index_tuple_selector_kwargs,
        scorer_kwargs, truther_kwargs:
        dictionaries of initialization parameters for the objects.
    head_nums: the indices of the heads to whose values to apply *weights*, corresponding
        to *EncodedDocument.head_infos()* and *PolyprobeModel.head_infos()*, in descending
        order by the scores obtained with the dev dataset.
    weights: the model weights, whose semantics depend on the probe components.
    trained_on_dataset_descriptions: a set of (dataset source, dataset identifier) tuples
        specifying the training datasets. Used to prevent a situation where
        train/dev/test splits are derived ad-hoc from a dataset source that does not
        have all three splits once at training time and then again during a later evaluation,
        which could lead to test data becoming polluted with train or dev data. Some older
        persisted models lack this field, but none of them were trained with datasets that are
        affected by the issue.
    num_head_results_to_pool: the number of heads from the beginning of head_nums/weights
        that yielded the best score with the dev dataset when their results were pooled
        using pooler_name with pooler_kwargs, or 0 where the optimal number has not yet
        been established.
    unpooled_evaluation_scores: a dictionary from dataset split names to the scores achieved at
        individual heads; index-matched to head_nums.
    pooled_evaluation_scores: a dictionary from dataset split names to scores achieved by pooling
        the logits returned at the first n heads; index-matched to head nums.
    num_positive_index_tuples: a dictionary from dataset split names to the number of positively
        labelled index tuples in each.
    positive_prevalences: a dictionary from dataset split names to the proportion of positively
        labelled index tuples in each.
    """

    label: str
    order: tuple[int, ...]
    probe_name: str
    probe_kwargs: dict[str, Any]
    probe_component_names: list[str]
    pooler_name: str
    pooler_kwargs: dict[str, Any]
    index_tuple_selector_name: str
    index_tuple_selector_kwargs: dict[str, Any]
    scorer_name: str
    scorer_kwargs: dict[str, Any]
    truther_name: str
    truther_kwargs: dict[str, Any]
    head_nums: list[int]
    weights: Tensor
    trained_on_dataset_descriptions: set[tuple[str, str]]
    test_evaluation: PolyprobeLabelEvaluation
    num_head_results_to_pool: int = 0
    unpooled_evaluation_scores: dict[DatasetSourceUsage, list[float]] = field(
        default_factory=dict
    )
    pooled_evaluation_scores: dict[DatasetSourceUsage, list[float]] = field(
        default_factory=dict
    )
    num_positive_index_tuples: dict[DatasetSourceUsage, int] = field(
        default_factory=dict
    )
    positive_prevalences: dict[DatasetSourceUsage, float] = field(default_factory=dict)

    @property
    def num_heads(self) -> int:
        return len(self.head_nums)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "order": self.order,
            "probe_name": self.probe_name,
            "probe_kwargs": self.probe_kwargs,
            "probe_component_names": self.probe_component_names,
            "pooler_name": self.pooler_name,
            "pooler_kwargs": self.pooler_kwargs,
            "index_tuple_selector_name": self.index_tuple_selector_name,
            "index_tuple_selector_kwargs": self.index_tuple_selector_kwargs,
            "scorer_name": self.scorer_name,
            "scorer_kwargs": self.scorer_kwargs,
            "truther_name": self.truther_name,
            "truther_kwargs": self.truther_kwargs,
            "head_nums": self.head_nums,
            "weights": self.weights,
            "trained_on_dataset_descriptions": self.trained_on_dataset_descriptions,
            "num_head_results_to_pool": self.num_head_results_to_pool,
            "unpooled_evaluation_scores": self.unpooled_evaluation_scores,
            "pooled_evaluation_scores": self.pooled_evaluation_scores,
            "num_positive_index_tuples": self.num_positive_index_tuples,
            "positive_prevalences": self.positive_prevalences,
            "test_evaluation": self.test_evaluation.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolyprobeLabelModel":

        return cls(
            label=data["label"],
            order=data["order"],
            probe_name=data["probe_name"],
            probe_kwargs=data["probe_kwargs"],
            probe_component_names=data["probe_component_names"],
            pooler_name=data["pooler_name"],
            pooler_kwargs=data["pooler_kwargs"],
            index_tuple_selector_name=data["index_tuple_selector_name"],
            index_tuple_selector_kwargs=data["index_tuple_selector_kwargs"],
            scorer_name=data["scorer_name"],
            scorer_kwargs=data["scorer_kwargs"],
            truther_name=data["truther_name"],
            truther_kwargs=data["truther_kwargs"],
            head_nums=data["head_nums"],
            weights=data["weights"],
            trained_on_dataset_descriptions=data.get(
                "trained_on_dataset_descriptions", set()
            ),
            num_head_results_to_pool=data["num_head_results_to_pool"],
            unpooled_evaluation_scores=data["unpooled_evaluation_scores"],
            pooled_evaluation_scores=data["pooled_evaluation_scores"],
            num_positive_index_tuples=data["num_positive_index_tuples"],
            positive_prevalences=data["positive_prevalences"],
            test_evaluation=PolyprobeLabelEvaluation.from_dict(data["test_evaluation"]),
        )

    def get_stop_at_layer(
        self, head_infos: list[tuple[int, int]], stop_at_num_head_results_to_pool: bool
    ) -> int:
        """Returns the number of layers that need to be encoded to service this label model."""
        head_nums = self.head_nums
        if stop_at_num_head_results_to_pool and self.num_head_results_to_pool > 0:
            head_nums = head_nums[: self.num_head_results_to_pool]
        return head_infos[max(head_nums)][0] + 1


@dataclass
class PolyprobeModel:
    """
    A model loadable by the library, containing one or more label models.

    lm_name: the Hugging Face name of the LM, e.g. "Qwen/Qwen3-4B".
    head_infos: a list of (<layer no>, <head no>) tuples describing the head at each head index.
            In architectures where not all layers are attention layers, not every layer
            will have entries in the list.
    label_models: the label models.
    description: an optional textual description supplied by the user at training time.
    """

    lm_name: str
    head_infos: list[tuple[int, int]]
    label_models: list[PolyprobeLabelModel]
    description: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lm_name": self.lm_name,
            "head_infos": self.head_infos,
            "label_models": [
                label_model.to_dict() for label_model in self.label_models
            ],
            "description": self.description,
        }

    @property
    def min_stop_at_layer(self) -> int:
        """
        min_stop_at_layer: the minimum number of layers over which a document must be encoded
            for this model to carry out inference on it.
        """
        return max(
            label_model.get_stop_at_layer(self.head_infos, True)
            for label_model in self.label_models
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolyprobeModel":
        return cls(
            lm_name=data["lm_name"],
            head_infos=data["head_infos"],
            label_models=[
                PolyprobeLabelModel.from_dict(label_model_data)
                for label_model_data in data["label_models"]
            ],
            description=data["description"],
        )

    @property
    def pooler_name(self) -> str:
        if len(self.label_models) < 1:
            raise ValueError("Model does not contain any label models.")
        return self.label_models[0].pooler_name
