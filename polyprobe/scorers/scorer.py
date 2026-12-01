# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import ABC, abstractmethod

from polyprobe.model import PolyprobeLabelEvaluation

logger = logging.getLogger(__name__)


class Scorer(ABC):
    """A scorer uses one or more evaluation metrics to order
    individual head results or pooled head results.
    """

    @classmethod
    def format_score(cls, score: float) -> str:
        """Formats a raw float score as a percentage."""
        return f"{score * 100:.2f}%"

    @classmethod
    @abstractmethod
    def get_score_label(cls) -> str:
        """Returns a label characterising the score, e.g. 'f1'."""

    def score_label_evaluation(
        self, label_evaluation: PolyprobeLabelEvaluation
    ) -> float:
        """Assigns a score to a label evaluation and returns it.
        A higher score indicates higher predictive capability.
        """
        self.score_label_evaluation_impl(label_evaluation)
        return label_evaluation.score

    @abstractmethod
    def score_label_evaluation_impl(
        self, label_evaluation: PolyprobeLabelEvaluation
    ) -> None:
        """Assigns a score to a label evaluation.
        A higher score indicates higher predictive capability.
        """
