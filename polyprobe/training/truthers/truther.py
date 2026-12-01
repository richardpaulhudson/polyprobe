# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from polyprobe.document import DocumentPiece, TrainingLabel

logger = logging.getLogger(__name__)


class Truther(ABC):
    """
    Using the information added to a document piece by a training labeller, a truther
    marks one or more index tuples as having the label in question for probe training
    and evaluation. Additionally, it may remove index tuples from the supplied list,
    thereby excluding these index tuples from training and evaluation, which is
    equivalent to marking them as neutral, i.e. neither positive nor negative.

    In the most obvious case, the truther will mark as true one or more of the tokens
    or relations specified by the dataset source. However, other cases are conceivable:
    for example, a dataset source might yield negative verbs within document pieces,
    and a truther could investigate whether the negation is recoverable from the final token
    within each piece, rather than more obviously from the piece corresponding to the verb.

    Returns a (truths, potentially reduced index tuples) tuple.
    """

    def get_truths(
        self,
        piece: DocumentPiece,
        index_tuples: Tensor,
        training_labels: list[TrainingLabel],
    ) -> tuple[Tensor, Tensor]:
        arity = index_tuples.shape[1]
        index_tuples_list = [tuple(i) for i in index_tuples.tolist()]
        if len(set(index_tuples_list)) != len(index_tuples_list):
            raise ValueError("index_tuples_list contains one or more duplicate values.")
        for training_label in training_labels:
            if len(training_label.order) != arity:
                raise ValueError(
                    f"Training label {training_label.name} does not have the same arity {arity} as the supplied index tuples."
                )
        candidate_to_row: dict[tuple[int, ...], int] = {
            tuple(int(x) for x in index_tuple.tolist()): row_idx
            for row_idx, index_tuple in enumerate(index_tuples)
        }
        truths, index_tuples = self.get_truths_impl(
            piece, index_tuples, training_labels, candidate_to_row
        )
        if truths.dtype != torch.bool:
            raise ValueError("The truths tensor must have dtype bool.")
        return truths, index_tuples

    @abstractmethod
    def get_truths_impl(
        self,
        piece: DocumentPiece,
        index_tuples: Tensor,
        training_labels: list[TrainingLabel],
        candidate_to_row: dict[tuple[int, ...], int],
    ) -> tuple[Tensor, Tensor]:
        """
        Assign truth values to candidate LM-token index tuples, optionally removing
        candidates that should be excluded from training and evaluation.

        piece: the document piece, including its training tokens and their mappings
            to LM-token indices.
        index_tuples: a tensor of shape (num_candidates, arity), with each row
            containing a candidate tuple of LM-token indices.
        training_labels: the training labels to process. Their interpretation
            depends on the truther implementation.
        candidate_to_row: a mapping from candidate tuples to their row indices in
            the supplied index_tuples tensor, before any candidates are removed.

        Returns (truths, retained_index_tuples), where:
            truths is a boolean tensor of shape (num_retained,).
            retained_index_tuples has shape (num_retained, arity).

        Each truths[r] describes retained_index_tuples[r]: True marks a positive
        example and False marks a negative example. Removed candidates are neutral
        and do not participate in training or evaluation.

        The returned tensors remain on the input index_tuples device. Retained
        candidates preserve their original order.
        """

    @abstractmethod
    def check_label_and_order(self, label: str, order: tuple[int, ...]) -> None:
        """
        Raises a *ValueError* if this truther implementation cannot process this label/order combination.
        """
