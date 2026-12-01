# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

from polyprobe.model import PolyprobeLabelEvaluation

from .scorer import Scorer

logger = logging.getLogger(__name__)


class F1Scorer(Scorer):
    """Scores according to the maximum F1 achieved over the evaluated score thresholds."""

    @classmethod
    def get_score_label(cls) -> str:
        return "F1"

    def score_label_evaluation_impl(
        self, label_evaluation: PolyprobeLabelEvaluation
    ) -> None:
        label_evaluation.score = label_evaluation.best_f1
