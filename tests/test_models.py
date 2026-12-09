# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for model.py using small synthetic models and CPU tensors.

Layer tests use head_infos ordered by layer, as expected by the current model.
Recall-log tests use a threshold whose achieved recall equals its target.
"""

from dataclasses import fields
from io import BytesIO
from typing import Any, cast

import pytest
import torch
from common import make_evaluation

from polyprobe.model import (
    PolyprobeLabelEvaluation,
    PolyprobeLabelModel,
    PolyprobeModel,
)

HEAD_INFOS = [(0, 0), (0, 1), (2, 0), (5, 0)]


def _label_model(label: str = "nsubj") -> PolyprobeLabelModel:
    return PolyprobeLabelModel(
        label=label,
        order=(0, 1),
        probe_name="DenseFeedForwardProbe",
        probe_kwargs={"hidden_layer_shape": (1, 2)},
        probe_component_names=["LeftKProbeComponent", "RightQProbeComponent"],
        pooler_name="test-pooler",
        pooler_kwargs={"temperature": 0.5},
        index_tuple_selector_name="test-selector",
        index_tuple_selector_kwargs={"include_diagonal": True},
        scorer_name="test-scorer",
        scorer_kwargs={"custom_parameter": 0.75},
        truther_name="RandomTruther",
        truther_kwargs={"seed": 47},
        head_nums=[2, 0, 3],
        weights=torch.arange(9, dtype=torch.float32).reshape(3, 3),
        trained_on_dataset_descriptions=set(),
        test_evaluation=make_evaluation(),
    )


def _assert_label_model_equal(
    actual: PolyprobeLabelModel, expected: PolyprobeLabelModel
) -> None:
    # Whole-dataclass equality is ambiguous for multi-element tensors.
    for descriptor in fields(PolyprobeLabelModel):
        if descriptor.name != "weights":
            assert getattr(actual, descriptor.name) == getattr(
                expected, descriptor.name
            ), descriptor.name
    torch.testing.assert_close(actual.weights, expected.weights)
    assert isinstance(actual.test_evaluation, PolyprobeLabelEvaluation)


def test_evaluation_dictionary_round_trip() -> None:
    original = make_evaluation()
    original.head_nums = [2, 0]
    original.epoch = 8
    original.score = 0.625
    original.diagnostic_log_lines = {"Median scoring labelled": ["middle"]}
    restored = PolyprobeLabelEvaluation.from_dict(original.to_dict())
    assert restored == original
    assert restored is not original


def test_label_model_loads_legacy_examples() -> None:
    data = _label_model().to_dict()
    evaluation = data["test_evaluation"]
    del evaluation["diagnostic_log_lines"]
    evaluation["highest_scoring_non_labelled_log_lines"] = ["negative"]
    evaluation["lowest_scoring_labelled_log_lines"] = ["positive"]
    restored = PolyprobeLabelModel.from_dict(data)
    assert restored.test_evaluation.diagnostic_log_lines == {
        "Highest scoring non-labelled": ["negative"],
        "Lowest scoring labelled": ["positive"],
    }
    assert (
        "highest_scoring_non_labelled_log_lines"
        not in restored.test_evaluation.to_dict()
    )


@pytest.mark.parametrize("description", [None, "test model"])
def test_full_model_pt_round_trip(description: str | None) -> None:
    original = PolyprobeModel(
        lm_name="test-lm",
        head_infos=list(HEAD_INFOS),
        label_models=[_label_model(), _label_model("obj")],
        description=description,
    )
    original.label_models[0].trained_on_dataset_descriptions = {
        ("FirstSource", "shared"),
        ("FirstSource", "extra"),
    }
    original.label_models[1].trained_on_dataset_descriptions = {
        ("OtherSource", "shared")
    }
    buffer = BytesIO()
    torch.save(original.to_dict(), buffer)
    buffer.seek(0)
    payload = cast(
        dict[str, Any], torch.load(buffer, map_location="cpu", weights_only=True)
    )
    restored = PolyprobeModel.from_dict(payload)
    assert restored.lm_name == original.lm_name
    assert restored.head_infos == original.head_infos
    assert restored.description == description
    assert len(restored.label_models) == 2
    assert isinstance(restored.head_infos[0], tuple)
    for actual, expected in zip(restored.label_models, original.label_models):
        _assert_label_model_equal(actual, expected)
        assert isinstance(actual.order, tuple)
        assert all(
            isinstance(key, int)
            for key in actual.test_evaluation.threshold_by_recall_percent
        )


@pytest.mark.parametrize("heads", [[], [1, 2]])
def test_head_num_rejects_non_single_head_evaluations(heads: list[int]) -> None:
    evaluation = make_evaluation()
    evaluation.head_nums = heads
    with pytest.raises(ValueError, match="single head"):
        _ = evaluation.head_num


def test_single_head_and_prevalence() -> None:
    evaluation = make_evaluation()
    evaluation.head_nums = [7]
    assert evaluation.head_num == 7
    assert evaluation.positive_prevalence == pytest.approx(0.2)


@pytest.mark.parametrize(
    "optimal_count, use_optimal, expected",
    [
        (0, True, 6),
        (0, False, 6),
        (1, True, 3),
        (2, True, 3),
        (3, True, 6),
        (1, False, 6),
    ],
)
def test_stop_at_layer_uses_selected_head_prefix_or_all_heads(
    optimal_count: int, use_optimal: bool, expected: int
) -> None:
    model = _label_model()
    model.num_head_results_to_pool = optimal_count
    assert model.num_heads == 3
    assert model.get_stop_at_layer(HEAD_INFOS, use_optimal) == expected
    assert model.head_nums == [2, 0, 3]


@pytest.mark.parametrize("second_pool_size, expected_depth", [(1, 3), (2, 6), (0, 6)])
def test_model_min_stop_at_layer_covers_selected_heads_of_each_label(
    second_pool_size: int, expected_depth: int
) -> None:
    first, second = _label_model(), _label_model("obj")
    first.head_nums = [2, 0]
    second.head_nums = [1, 3]
    first.num_head_results_to_pool = 1
    second.num_head_results_to_pool = second_pool_size
    model = PolyprobeModel("test-lm", list(HEAD_INFOS), [first, second], None)
    assert model.min_stop_at_layer == expected_depth
    assert model.pooler_name == "test-pooler"


def test_pooler_name_rejects_model_without_label_models() -> None:
    model = PolyprobeModel("test-lm", list(HEAD_INFOS), [], None)
    with pytest.raises(ValueError, match="does not contain any label models"):
        _ = model.pooler_name


def test_evaluation_short_representation() -> None:
    assert (
        make_evaluation().get_short_repr()
        == "AP: 62.50%; ROC-AUC: 0.8123; best f1: 50.00%"
    )


def test_stats_for_available_recall_threshold() -> None:
    assert make_evaluation().get_stats_log_line_for_recall_threshold(50) == (
        "specified recall threshold: 50%; evaluated precision: 50.00%; num positive index tuples: 20; positive prevalence: 20.00%"
    )


def test_stats_for_missing_recall_threshold_raises() -> None:
    with pytest.raises(ValueError, match="no threshold for recall percent 75"):
        make_evaluation().get_stats_log_line_for_recall_threshold(75)


def test_overall_stats_include_nonperfect_recall_details() -> None:
    evaluation = make_evaluation()

    basic = evaluation.get_overall_stats_log_lines(False)
    detailed = evaluation.get_overall_stats_log_lines(True)

    assert len(basic) == 2
    assert len(detailed) == 4
    assert detailed[:2] == basic
    assert "precision at best f1: 50.00%" in basic[0]
    assert "Average precision: 62.50%" in basic[1]
    assert "ROC-AUC: 0.8123" in basic[1]
    assert "positive prevalence: 20.00%" in basic[1]
    assert "Rank fractions at recall percentages:" in detailed[2]
    assert "50%:  20.00%" in detailed[2]
    assert "Precisions at recall percentages:" in detailed[3]
    assert "100%:  25.00%" in detailed[3]


def test_recall_stats_calculate_f1_from_distinct_precision_and_recall(
    label_evaluation: PolyprobeLabelEvaluation,
) -> None:
    assert label_evaluation.get_stats_log_line_for_recall_threshold(45) == (
        "specified recall threshold: 45%; evaluated precision: 100.00%; num positive index tuples: 11; positive prevalence: 1.10%"
    )


@pytest.mark.parametrize(
    ("log_recall_percent_stats", "indices_to_include"),
    [
        (True, [0, 1, 2, 3]),
        (False, [0, 1]),
    ],
)
def test_get_overall_stats_log_lines(
    label_evaluation: PolyprobeLabelEvaluation,
    log_recall_percent_stats: bool,
    indices_to_include: list[int],
) -> None:
    expected_log_lines = [
        "Best f1: 100.00%; precision at best f1: 100.00%; recall at best f1: 100.00%; rank fraction at best f1: 1.10%",
        "Average precision: 100.00%; ROC-AUC: 1.0000; normalized median positive rank score: 1.0000; num positive index tuples: 11; positive prevalence: 1.10%",
        "Rank fractions at recall percentages: 5%:   1.10%; 10%:   1.10%; 15%:   1.10%; 20%:   1.10%; 25%:   1.10%; 30%:   1.10%; 35%:   1.10%; 40%:   1.10%; 45%:   1.10%; 50%:   1.10%; 55%:   1.10%; 60%:   1.10%; 65%:   1.10%; 70%:   1.10%; 75%:   1.10%; 80%:   1.10%; 85%:   1.10%; 90%:   1.10%; 95%:   1.10%; 100%:   1.10%",
        "Precisions at recall percentages:     5%: 100.00%; 10%: 100.00%; 15%: 100.00%; 20%: 100.00%; 25%: 100.00%; 30%: 100.00%; 35%: 100.00%; 40%: 100.00%; 45%: 100.00%; 50%: 100.00%; 55%: 100.00%; 60%: 100.00%; 65%: 100.00%; 70%: 100.00%; 75%: 100.00%; 80%: 100.00%; 85%: 100.00%; 90%: 100.00%; 95%: 100.00%; 100%: 100.00%",
    ]
    assert label_evaluation.get_overall_stats_log_lines(log_recall_percent_stats) == [
        ll
        for ll_idx, ll in enumerate(expected_log_lines)
        if ll_idx in indices_to_include
    ]


def test_evaluation_default_lists_are_independent() -> None:
    first, second = make_evaluation(), make_evaluation()
    first.head_nums.append(1)
    first.diagnostic_log_lines["All labelled"] = ["positive"]
    assert second.head_nums == []
    assert second.diagnostic_log_lines == {}


def test_label_model_default_dictionaries_are_independent() -> None:
    first, second = _label_model(), _label_model()
    first.unpooled_evaluation_scores["dev"] = [0.5]
    first.pooled_evaluation_scores["dev"] = [0.6]
    first.num_positive_index_tuples["dev"] = 20
    first.positive_prevalences["dev"] = 0.2
    assert second.unpooled_evaluation_scores == {}
    assert second.pooled_evaluation_scores == {}
    assert second.num_positive_index_tuples == {}
    assert second.positive_prevalences == {}


def test_load_label_model_without_training_dataset_metadata() -> None:
    payload = _label_model().to_dict()
    del payload["trained_on_dataset_descriptions"]
    restored = PolyprobeLabelModel.from_dict(payload)
    assert restored.trained_on_dataset_descriptions == set()
