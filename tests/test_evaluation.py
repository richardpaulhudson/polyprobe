# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch
from torch import Tensor

from polyprobe.config import RunConfig
from polyprobe.document import DocumentPieceList
from polyprobe.evaluation import LabelEvaluator
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import PolyprobeLabelEvaluation, PolyprobeModel
from polyprobe.registry import PolyprobeRegistry


@pytest.fixture
def metric_evaluator(registry: PolyprobeRegistry) -> LabelEvaluator:
    return LabelEvaluator(
        registry=registry,
        lm_encoder=Mock(spec=LMEncoder),
        run_config=RunConfig(),
        probe_name="LinearProbe",
        probe_kwargs={},
        probe_component_names=[],
        maximum_tensor_mebibytes=1,
        device=torch.device("cpu"),
    )


@pytest.mark.model
def test_evaluate_heads_preserves_global_head_numbers(
    head_evaluations: list[PolyprobeLabelEvaluation],
) -> None:
    assert [evaluation.head_num for evaluation in head_evaluations] == [221, 222, 223]


@pytest.mark.model
@pytest.mark.parametrize("head_index", [0, 1, 2], ids=["nsubj", "non-nsubj", "random"])
def test_head_metrics_are_bounded(
    head_evaluations: list[PolyprobeLabelEvaluation], head_index: int
) -> None:
    evaluation = head_evaluations[head_index]
    assert 0.0 <= evaluation.best_f1 <= 1.0
    assert 0.0 <= evaluation.precision_at_best_f1 <= 1.0
    assert 0.0 <= evaluation.recall_at_best_f1 <= 1.0
    assert 0.0 <= evaluation.roc_auc <= 1.0
    assert 0.0 <= evaluation.normalized_median_positive_rank_score <= 1.0
    assert 0.0 <= evaluation.average_precision <= 1.0


@pytest.mark.model
@pytest.mark.parametrize("distractor_index", [1, 2], ids=["non-nsubj", "random"])
def test_planted_head_outranks_distractors(
    head_evaluations: list[PolyprobeLabelEvaluation], distractor_index: int
) -> None:
    planted_nsubj = head_evaluations[0]
    distractor = head_evaluations[distractor_index]
    assert planted_nsubj.best_f1 > distractor.best_f1
    assert planted_nsubj.precision_at_best_f1 > distractor.precision_at_best_f1
    assert planted_nsubj.best_f1_rank_fraction < distractor.best_f1_rank_fraction
    assert planted_nsubj.roc_auc > distractor.roc_auc
    assert planted_nsubj.average_precision > distractor.average_precision


@pytest.mark.model
@pytest.mark.parametrize("head_index", [0, 1, 2], ids=["nsubj", "non-nsubj", "random"])
def test_auc_and_median_rank_agree_for_repeated_piece(
    head_evaluations: list[PolyprobeLabelEvaluation], head_index: int
) -> None:
    # This relationship is specific to the repeated one-positive-piece scenario.
    evaluation = head_evaluations[head_index]
    assert (
        abs(evaluation.roc_auc - evaluation.normalized_median_positive_rank_score) < 0.1
    )


@pytest.mark.model
def test_head_prevalence_and_counts_match_ground_truth(
    head_evaluations: list[PolyprobeLabelEvaluation],
    repeated_nsubj_targets: tuple[list[Tensor], list[Tensor]],
) -> None:
    planted_nsubj, planted_not_nsubj, random = head_evaluations
    assert (
        planted_nsubj.positive_prevalence
        == planted_not_nsubj.positive_prevalence
        == random.positive_prevalence
    )
    index_tuples_list, truths_list = repeated_nsubj_targets
    num_index_tuples = sum(index_tuples.shape[0] for index_tuples in index_tuples_list)
    num_positive_index_tuples = sum(int(truths.sum().item()) for truths in truths_list)
    for evaluation in head_evaluations:
        assert evaluation.num_index_tuples == num_index_tuples
        assert evaluation.num_positive_index_tuples == num_positive_index_tuples
        assert (
            evaluation.positive_prevalence
            == evaluation.num_positive_index_tuples / evaluation.num_index_tuples
        )


@pytest.mark.model
def test_planted_head_recall_statistics(
    head_evaluations: list[PolyprobeLabelEvaluation],
) -> None:
    planted_nsubj = head_evaluations[0]
    assert set(planted_nsubj.threshold_by_recall_percent) == set(range(5, 101, 5))
    assert (
        planted_nsubj.threshold_by_recall_percent[5]
        == planted_nsubj.threshold_by_recall_percent[100]
    )
    assert (
        planted_nsubj.rank_fraction_by_recall_percent[5]
        <= planted_nsubj.rank_fraction_by_recall_percent[100]
    )
    # Preserve the original scenario-specific precision assertion. Precision is
    # not generally monotonic as recall increases.
    assert (
        planted_nsubj.precision_by_recall_percent[5]
        <= planted_nsubj.precision_by_recall_percent[100]
    )


@pytest.mark.model
def test_planted_head_has_better_low_recall_statistics(
    head_evaluations: list[PolyprobeLabelEvaluation],
) -> None:
    planted_nsubj, planted_not_nsubj, random = head_evaluations
    assert (
        planted_nsubj.rank_fraction_by_recall_percent[5]
        <= planted_not_nsubj.rank_fraction_by_recall_percent[5]
    )
    assert (
        planted_nsubj.rank_fraction_by_recall_percent[5]
        < random.rank_fraction_by_recall_percent[5]
    )
    assert (
        planted_nsubj.precision_by_recall_percent[5]
        > planted_not_nsubj.precision_by_recall_percent[5]
    )
    assert (
        planted_nsubj.precision_by_recall_percent[5]
        > random.precision_by_recall_percent[5]
    )


@pytest.mark.model
def test_selected_pooling_reports_selected_heads(
    passthrough_evaluation: PolyprobeLabelEvaluation,
    mean_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert passthrough_evaluation.head_nums == [221]
    assert mean_evaluation.head_nums == [221, 222]


@pytest.mark.model
def test_passthrough_outperforms_mean_with_distractor_head(
    passthrough_evaluation: PolyprobeLabelEvaluation,
    mean_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert passthrough_evaluation.best_f1 > mean_evaluation.best_f1
    assert (
        passthrough_evaluation.precision_at_best_f1
        > mean_evaluation.precision_at_best_f1
    )
    assert (
        passthrough_evaluation.best_f1_rank_fraction
        < mean_evaluation.best_f1_rank_fraction
    )
    assert passthrough_evaluation.roc_auc > mean_evaluation.roc_auc


@pytest.mark.model
def test_pooling_does_not_change_prevalence(
    passthrough_evaluation: PolyprobeLabelEvaluation,
    mean_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert (
        passthrough_evaluation.positive_prevalence
        == mean_evaluation.positive_prevalence
    )


@pytest.mark.model
def test_mean_pooling_recall_statistics(
    passthrough_evaluation: PolyprobeLabelEvaluation,
    mean_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert set(mean_evaluation.threshold_by_recall_percent) == set(range(5, 101, 5))
    assert (
        mean_evaluation.rank_fraction_by_recall_percent[5]
        <= mean_evaluation.rank_fraction_by_recall_percent[100]
    )
    # This precision relationship is an expectation of this particular scenario.
    assert (
        mean_evaluation.precision_by_recall_percent[5]
        <= mean_evaluation.precision_by_recall_percent[100]
    )
    assert (
        passthrough_evaluation.rank_fraction_by_recall_percent[5]
        <= mean_evaluation.rank_fraction_by_recall_percent[5]
    )


@pytest.mark.model
def test_lowest_scoring_labelled_examples_are_limited_to_two(
    passthrough_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert passthrough_evaluation.diagnostic_log_lines["Lowest scoring labelled"] == [
        "(0—36) The brewrif surprissed the fwoefinwo: rif (8: 11) -> ed (20: 22)",
        "(0—36) The brewrif surprissed the fwoefinwo: rif (8: 11) -> ed (20: 22)",
    ]


@pytest.mark.model
def test_highest_scoring_non_labelled_examples_are_limited_to_two(
    passthrough_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert passthrough_evaluation.diagnostic_log_lines[
        "Highest scoring non-labelled"
    ] == [
        "(0—36) The brewrif surprissed the fwoefinwo: rif (8: 11) -> ef (30: 32)",
        "(0—36) The brewrif surprissed the fwoefinwo: rif (8: 11) -> ef (30: 32)",
    ]


@pytest.mark.parametrize(
    "truths",
    [[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
    ids=["negative-first-within-tie", "positive-first-within-tie"],
)
def test_ranking_metrics_include_whole_score_ties(
    metric_evaluator: LabelEvaluator, truths: list[float]
) -> None:
    # Two positives among four candidates; the middle two scores are tied.
    # Expected values are hand-calculated, independently of the implementation.
    evaluations = metric_evaluator._evaluate_results(
        torch.tensor([[3.0, 2.0, 2.0, 1.0]]),
        torch.tensor([truths]),
        2,
    )
    assert len(evaluations) == 1
    evaluation = evaluations[0]
    assert evaluation.best_f1 == pytest.approx(4 / 5)
    assert evaluation.threshold_at_best_f1 == 2.0
    assert evaluation.precision_at_best_f1 == pytest.approx(2 / 3)
    assert evaluation.recall_at_best_f1 == 1.0
    assert evaluation.best_f1_rank_fraction == 3 / 4
    assert evaluation.roc_auc == pytest.approx(7 / 8)
    assert evaluation.average_precision == pytest.approx(5 / 6)
    assert evaluation.normalized_median_positive_rank_score == pytest.approx(7 / 8)
    assert evaluation.threshold_by_recall_percent == {
        percent: 3.0 if percent <= 50 else 2.0 for percent in range(5, 101, 5)
    }
    assert evaluation.rank_fraction_by_recall_percent == {
        percent: 1 / 4 if percent <= 50 else 3 / 4 for percent in range(5, 101, 5)
    }
    assert evaluation.precision_by_recall_percent == pytest.approx(
        {percent: 1.0 if percent <= 50 else 2 / 3 for percent in range(5, 101, 5)}
    )


@pytest.mark.parametrize(
    ("truths", "message"),
    [
        ([0.0, 0.0], "zero positive labels"),
        ([1.0, 1.0], "zero negative labels"),
    ],
)
def test_ranking_rejects_truths_with_only_one_class(
    metric_evaluator: LabelEvaluator, truths: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        metric_evaluator._get_truths_and_num_pos([torch.tensor(truths)])


@pytest.mark.model
def test_single_piece_evaluation_log_lines(
    label_evaluator: LabelEvaluator,
    evaluated_model: PolyprobeModel,
    english_nonsense: DocumentPieceList,
    single_nsubj_targets: tuple[list[Tensor], list[Tensor]],
) -> None:
    index_tuples_list, truths_list = single_nsubj_targets
    evaluation = label_evaluator.evaluate_label_model_at_selected_pooling(
        evaluated_model.label_models[0],
        english_nonsense.pieces,
        index_tuples_list,
        truths_list,
        False,
        "",
    )
    expected_log_lines = [
        "Best f1: 100.00%; precision at best f1: 100.00%; recall at best f1: 100.00%; rank fraction at best f1: 1.37%",
        "Average precision: 100.00%; ROC-AUC: 1.0000; normalized median positive rank score: 1.0000; num positive index tuples: 1; positive prevalence: 1.37%",
        "Rank fractions at recall percentages: 5%:   1.37%; 10%:   1.37%; 15%:   1.37%; 20%:   1.37%; 25%:   1.37%; 30%:   1.37%; 35%:   1.37%; 40%:   1.37%; 45%:   1.37%; 50%:   1.37%; 55%:   1.37%; 60%:   1.37%; 65%:   1.37%; 70%:   1.37%; 75%:   1.37%; 80%:   1.37%; 85%:   1.37%; 90%:   1.37%; 95%:   1.37%; 100%:   1.37%",
        "Precisions at recall percentages:     5%: 100.00%; 10%: 100.00%; 15%: 100.00%; 20%: 100.00%; 25%: 100.00%; 30%: 100.00%; 35%: 100.00%; 40%: 100.00%; 45%: 100.00%; 50%: 100.00%; 55%: 100.00%; 60%: 100.00%; 65%: 100.00%; 70%: 100.00%; 75%: 100.00%; 80%: 100.00%; 85%: 100.00%; 90%: 100.00%; 95%: 100.00%; 100%: 100.00%",
        "",
        "Highest scoring non-labelled:",
        "(0—36) The brewrif surprissed the fwoefinwo: rif (8: 11) -> ef (30: 32)",
        "(0—36) The brewrif surprissed the fwoefinwo: iss (17: 20) -> ed (20: 22)",
        "",
        "Median scoring non-labelled:",
        *evaluation.diagnostic_log_lines["Median scoring non-labelled"],
        "",
        "Lowest scoring non-labelled:",
        *evaluation.diagnostic_log_lines["Lowest scoring non-labelled"],
        "",
        "All labelled:",
        "(0—36) The brewrif surprissed the fwoefinwo: rif (8: 11) -> ed (20: 22)",
    ]
    assert (
        label_evaluator.get_label_model_evaluation_log_lines(evaluation)
        == expected_log_lines
    )


@pytest.mark.parametrize(
    "order, expected_negative, expected_positive",
    [
        (
            (0, 1),
            "rif (8: 11) -> ef (30: 32)",
            "rif (8: 11) -> ed (20: 22)",
        ),
        (
            (1, 0),
            "ef (30: 32) -> rif (8: 11)",
            "ed (20: 22) -> rif (8: 11)",
        ),
    ],
)
def test_diagnostic_examples_render_relationship_order(
    metric_evaluator: LabelEvaluator,
    english_nonsense: DocumentPieceList,
    order: tuple[int, ...],
    expected_negative: str,
    expected_positive: str,
) -> None:
    metric_evaluator.run_config.num_diagnostic_examples_per_group = 1
    piece = english_nonsense.pieces[0]

    (groups,) = metric_evaluator._get_diagnostic_examples(
        pieces=[piece],
        index_tuples_list=[torch.tensor([[2, 5], [2, 9]], dtype=torch.long)],
        sorted_truths=torch.tensor([[0.0, 1.0]]),
        sorted_idxs=torch.tensor([[1, 0]], dtype=torch.long),
        order=order,
    )

    prefix = "(0—36) The brewrif surprissed the fwoefinwo: "
    assert groups["All non-labelled"] == [prefix + expected_negative]
    assert groups["All labelled"] == [prefix + expected_positive]


def test_diagnostic_ranks_by_class_and_evaluation(
    metric_evaluator: LabelEvaluator, monkeypatch: pytest.MonkeyPatch
) -> None:
    metric_evaluator.run_config.num_diagnostic_examples_per_group = 2
    monkeypatch.setattr(
        metric_evaluator,
        "_get_example_reprs",
        lambda refs, order: [str(indices[0]) for _, indices in refs],
    )
    indices = torch.arange(14)
    rows = torch.stack([indices, indices.flip(0)])
    forward, reverse = metric_evaluator._get_diagnostic_examples(
        [Mock()], [indices[:, None]], (rows % 2) * (rows < 12), rows, (0,)
    )
    assert forward == {
        "Highest scoring non-labelled": ["0", "2"],
        "Median scoring non-labelled": ["6", "8"],
        "Lowest scoring non-labelled": ["13", "12"],
        "Highest scoring labelled": ["1", "3"],
        "Median scoring labelled": ["5", "7"],
        "Lowest scoring labelled": ["11", "9"],
    }
    assert reverse["Highest scoring labelled"] == ["11", "9"]
    assert reverse["Median scoring non-labelled"] == ["8", "6"]


def test_diagnostic_default_cutoff(
    metric_evaluator: LabelEvaluator, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        metric_evaluator,
        "_get_example_reprs",
        lambda refs, order: [str(indices[0]) for _, indices in refs],
    )
    indices = torch.arange(29)
    (groups,) = metric_evaluator._get_diagnostic_examples(
        [Mock()], [indices[:, None]], (indices < 14)[None, :], indices[None, :], (0,)
    )
    assert groups == {
        "All labelled": list(map(str, range(14))),
        "Highest scoring non-labelled": list(map(str, range(14, 19))),
        "Median scoring non-labelled": list(map(str, range(19, 24))),
        "Lowest scoring non-labelled": list(map(str, range(28, 23, -1))),
    }
