# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import abstractmethod
from itertools import product

import torch
from torch import Tensor

from polyprobe.document import DocumentPiece, MatchedTrainingToken, TrainingLabel

from .truther import Truther

logger = logging.getLogger(__name__)


class DirectTruther(Truther):
    """
    Direct truther implementations cover the typical case where the index tuples
    labelled as true correspond to the labels from the dataset source.

    The implementations differ by which index tuples corresponding to a training label are labelled
        as true, remembering that each training token may correspond to multiple LM tokens.
    """

    def __init__(self, neutralize: bool = False) -> None:
        """
        neutralize: if *True*, index tuples corresponding to a labelled tuple but not marked
        as true are removed, unless another label marks them as positive; if *False*, other index
        tuples corresponding to a labelled tuple but not marked as true are retained as false.
        """
        self.neutralize = neutralize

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

        this_piece_training_tokens = piece.training_tokens

        neutral_matching_combinations: list[tuple[int, ...]] = []
        for training_label in training_labels:
            all_matching_combinations = list(
                product(
                    *[
                        this_piece_training_tokens[
                            training_token_idx
                        ].matching_lm_token_idxs
                        for training_token_idx in training_label.training_token_idxs
                    ]
                )
            )
            for mc in all_matching_combinations:
                if mc not in candidate_to_row:
                    raise ValueError(
                        f"The training label combination {mc} does not correspond to an index tuple, which is not supported by direct truthers."
                    )
            pos_matching_combinations = set(
                product(
                    *self.get_pos_lm_token_idx_combinations(
                        this_piece_training_tokens, training_label
                    )
                )
            )
            neutral_matching_combinations.extend(
                mc
                for mc in all_matching_combinations
                if mc not in pos_matching_combinations
            )

            for mc in pos_matching_combinations:
                row_idx = candidate_to_row[mc]
                truths[row_idx] = True

        if self.neutralize:
            neutral_row_idxs = [
                candidate_to_row[mc] for mc in neutral_matching_combinations
            ]
            mask = torch.ones_like(truths, dtype=torch.bool, device=truths.device)
            mask[neutral_row_idxs] = False
            mask |= truths
            truths = truths[mask]
            index_tuples = index_tuples[mask]
        return truths, index_tuples

    @abstractmethod
    def get_pos_lm_token_idx_combinations(
        self,
        training_tokens: dict[int, MatchedTrainingToken],
        training_label: TrainingLabel,
    ) -> list[list[int]]:
        pass

    def check_label_and_order(self, label: str, order: tuple[int, ...]) -> None:
        if label == "_subword":
            raise ValueError(f"{type(self)} cannot process label {label}")


class AllToAllTruther(DirectTruther):
    """Each labelled training token within a labelled tuple corresponds to n LM tokens.
    Here index tuples are labelled positive for all combinations of LM tokens within all
    training tokens.

    e.g. if there is a relationship between LM tokens (2, 3) and LM tokens (6, 7),
    the positive index tuples will be (2, 6), (2, 7), (3, 6) and (3, 7).
    """

    def get_pos_lm_token_idx_combinations(
        self,
        training_tokens: dict[int, MatchedTrainingToken],
        training_label: TrainingLabel,
    ) -> list[list[int]]:
        return [
            training_tokens[training_token_idx].matching_lm_token_idxs
            for training_token_idx in training_label.training_token_idxs
        ]


class LastToLastTruther(DirectTruther):
    """Each labelled training token within a labelled tuple corresponds to n LM tokens.
    Here a single index tuple is labelled positive connecting the rightmost LM tokens corresponding
    to each training token.

    e.g. if there is a relationship between LM tokens (2, 3) and LM tokens (6, 7),
    the single positive index tuple will be (3, 7).
    """

    def get_pos_lm_token_idx_combinations(
        self,
        training_tokens: dict[int, MatchedTrainingToken],
        training_label: TrainingLabel,
    ) -> list[list[int]]:

        return [
            [training_tokens[training_token_idx].last_matching_lm_token_idx]
            for training_token_idx in training_label.training_token_idxs
        ]


class LastToAllTruther(DirectTruther):
    """Each labelled training token within a labelled tuple corresponds to n LM tokens.
    Here index tuples are labelled positive including only the rightmost LM token corresponding
    to the rightmost training token but all LM tokens corresponding to each training
    token further left. This truther is available for all arities but is only likely
    to make sense when arity==2.

    e.g. if there is a relationship between LM tokens (2, 3) and LM tokens (6, 7),
    the positive index tuples will be (2, 7) and (3, 7).
    """

    def get_pos_lm_token_idx_combinations(
        self,
        training_tokens: dict[int, MatchedTrainingToken],
        training_label: TrainingLabel,
    ) -> list[list[int]]:

        lm_token_idxss: list[list[int]] = []
        for idx, training_token_idx in enumerate(training_label.training_token_idxs):
            if idx + 1 < len(training_label.training_token_idxs):
                lm_token_idxss.append(
                    training_tokens[training_token_idx].matching_lm_token_idxs
                )
            else:
                lm_token_idxss.append(
                    [training_tokens[training_token_idx].last_matching_lm_token_idx]
                )
        return lm_token_idxss


class AllToLastTruther(DirectTruther):
    """Each labelled training token within a labelled tuple corresponds to n LM tokens.
    Here index tuples are labelled positive including all LM tokens corresponding to the
    rightmost training token but only the rightmost LM token corresponding to
    each training token further left. This truther is available for all arities
    but is only likely to make sense when arity==2.

    e.g. if there is a relationship between LM tokens (2, 3) and LM tokens (6, 7),
    the positive index tuples will be (3, 6) and (3, 7).
    """

    def get_pos_lm_token_idx_combinations(
        self,
        training_tokens: dict[int, MatchedTrainingToken],
        training_label: TrainingLabel,
    ) -> list[list[int]]:

        lm_token_idxss: list[list[int]] = []
        for idx, training_token_idx in enumerate(training_label.training_token_idxs):
            if idx + 1 < len(training_label.training_token_idxs):
                lm_token_idxss.append(
                    [training_tokens[training_token_idx].last_matching_lm_token_idx]
                )
            else:
                lm_token_idxss.append(
                    training_tokens[training_token_idx].matching_lm_token_idxs
                )
        return lm_token_idxss
