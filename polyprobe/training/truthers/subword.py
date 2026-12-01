# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
from torch import Tensor

from polyprobe.document import DocumentPiece, TrainingLabel

from .truther import Truther

logger = logging.getLogger(__name__)


class SubwordTruther(Truther):
    """
    The subword truther labels an index pair as true when the lefthand language-model token
    immediately precedes the righthand token and both belong to the same MatchedTrainingToken.
    """

    def get_truths_impl(
        self,
        piece: DocumentPiece,
        index_tuples: Tensor,
        training_labels: list[TrainingLabel],
        candidate_to_row: dict[tuple[int, ...], int],
    ) -> tuple[Tensor, Tensor]:
        truths = torch.zeros(
            index_tuples.shape[0], dtype=torch.bool, device=index_tuples.device
        )

        for training_token in piece.training_tokens.values():
            for token_idx_idx in range(1, len(training_token.matching_lm_token_idxs)):
                row = candidate_to_row[
                    (
                        training_token.matching_lm_token_idxs[token_idx_idx - 1],
                        training_token.matching_lm_token_idxs[token_idx_idx],
                    )
                ]
                truths[row] = True
        return truths, index_tuples

    def check_label_and_order(self, label: str, order: tuple[int, ...]) -> None:
        if label != "_subword" or order != (0, 1):
            raise ValueError(
                f"{type(self)} cannot process label {label} with order {order}"
            )
