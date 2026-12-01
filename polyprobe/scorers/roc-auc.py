# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

from polyprobe.model import PolyprobeLabelEvaluation

from .scorer import Scorer

logger = logging.getLogger(__name__)


class ROCAUCScorer(Scorer):
    """Scores according to ROC-AUC, i.e. the fraction of all positive-negative
    index-tuple pairs for which the model assigns a higher logit to the positive tuple,
    with ties counting as half a correctly ordered pair. Higher ROC-AUC values indicate
    better ranking.
    """

    @classmethod
    def get_score_label(cls) -> str:
        return "ROC-AUC"

    def score_label_evaluation_impl(
        self, label_evaluation: PolyprobeLabelEvaluation
    ) -> None:
        label_evaluation.score = label_evaluation.roc_auc
