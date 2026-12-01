# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
from common import SyntheticEvaluationFactory

from polyprobe.model import PolyprobeLabelEvaluation
from polyprobe.registry import PolyprobeRegistry


@pytest.mark.parametrize(
    "scorer_name, expected_label, expected_score",
    [
        ("AveragePrecisionScorer", "average precision", 0.25),
        ("F1Scorer", "F1", 0.50),
        ("ROCAUCScorer", "ROC-AUC", 0.75),
    ],
)
def test_scorer_selects_metric_and_returns_assigned_score(
    registry: PolyprobeRegistry,
    synthetic_evaluation_factory: SyntheticEvaluationFactory,
    scorer_name: str,
    expected_label: str,
    expected_score: float,
) -> None:
    evaluation = synthetic_evaluation_factory()
    evaluation.average_precision = 0.25
    evaluation.best_f1 = 0.50
    evaluation.roc_auc = 0.75
    evaluation.score = -1.0

    scorer = registry.get_scorer_type(scorer_name)()
    result = scorer.score_label_evaluation(evaluation)

    assert result == pytest.approx(expected_score)
    assert evaluation.score == pytest.approx(expected_score)
    assert scorer.get_score_label() == expected_label
    # Selecting a score should not change the underlying metrics.
    assert evaluation.average_precision == 0.25
    assert evaluation.best_f1 == 0.50
    assert evaluation.roc_auc == 0.75


@pytest.mark.model
@pytest.mark.parametrize("head_index", [0, 1, 2], ids=["nsubj", "non-nsubj", "random"])
def test_scorer_integration(
    registry: PolyprobeRegistry,
    head_evaluations: list[PolyprobeLabelEvaluation],
    head_index: int,
) -> None:
    # Scorers mutate their argument; do not modify the session-cached result.
    evaluation = deepcopy(head_evaluations[head_index])
    scorer = registry.get_scorer_type("ROCAUCScorer")()
    scorer.score_label_evaluation(evaluation)
    assert evaluation.score == evaluation.roc_auc


@pytest.mark.parametrize(
    "score, expected",
    [
        (0.0, "0.00%"),
        (1.0, "100.00%"),
        (0.5, "50.00%"),
        (0.123456, "12.35%"),
    ],
)
def test_format_score(
    registry: PolyprobeRegistry,
    score: float,
    expected: str,
) -> None:
    # Formatting is inherited from Scorer, so one subclass is sufficient.
    scorer_type = registry.get_scorer_type("F1Scorer")
    assert scorer_type.format_score(score) == expected
