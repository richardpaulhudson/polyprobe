# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

from polyprobe.model import PolyprobeLabelEvaluation

from .scorer import Scorer

logger = logging.getLogger(__name__)


class AveragePrecisionScorer(Scorer):
    """Scores according to average precision (AP), which summarizes the precision-recall curve
    as the weighted sum of precision values at distinct score thresholds, with each value
    weighted by the increase in recall from the preceding threshold.
    """

    @classmethod
    def get_score_label(cls) -> str:
        return "average precision"

    def score_label_evaluation_impl(
        self, label_evaluation: PolyprobeLabelEvaluation
    ) -> None:
        label_evaluation.score = label_evaluation.average_precision
