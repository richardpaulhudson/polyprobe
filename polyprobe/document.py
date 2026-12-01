# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import dataclass, field
from random import Random

from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingLabel:
    """A source annotation referencing training-token IDs within a document piece.

    name: the label name, which may be shared by different dataset sources.
    training_token_idxs: IDs of the training tokens taking part in the
        labelled relationship; these are not LM-token indices.
    order: the relationship's direction relative to training_token_idxs.
        For a pair (4, 6), order (0, 1) means 4 points to 6, while (1, 0)
        means 6 points to 4.
    """

    name: str
    training_token_idxs: tuple[int, ...]
    order: tuple[int, ...]


@dataclass(frozen=True)
class MatchedTrainingToken:
    """A training token aligned to one or more LM tokens in a piece.

    idx: the training-token ID referenced by TrainingLabel and used as the
        key in DocumentPiece.training_tokens.
    training_offsets: the character span (start inclusive, end exclusive)
        within the piece's text.
    matching_lm_token_idxs: matching LM-token indices in text order.
        Distinct training tokens may share LM-token indices.

    Freezing prevents field reassignment; the contained list remains mutable.
    """

    idx: int
    training_offsets: tuple[int, int]
    matching_lm_token_idxs: list[int]

    @property
    def last_matching_lm_token_idx(self) -> int:
        """Return the final entry in matching_lm_token_idxs.

        The list must be nonempty and ordered by token position for this
        to identify the rightmost matching LM token.
        """
        return self.matching_lm_token_idxs[-1]


@dataclass
class DocumentPiece:
    """A tokenized stretch of document text, typically a sentence.

    text: the text of this piece.
    input_ids: the LM token IDs encoding this piece.
    lm_offsets: character spans (start inclusive, end exclusive) relative
        to text, aligned with the LM-token sequence.
    identifier: a display identifier for training and evaluation.
    training_tokens: training tokens keyed by their training-token IDs.
    training_labels: labels referencing those training-token IDs.

    Training annotations default to empty collections.
    """

    text: str
    input_ids: Tensor
    lm_offsets: list[tuple[int, int]]
    identifier: str
    training_tokens: dict[int, MatchedTrainingToken] = field(default_factory=dict)
    training_labels: set[TrainingLabel] = field(default_factory=set)

    def get_training_labels(
        self, label: str, order: tuple[int, ...]
    ) -> list[TrainingLabel]:
        """Return labels whose name and order exactly match the supplied values.

        Result order is unspecified because training_labels is a set.
        Assert that each matching label contains one training-token ID per
        position in order.
        """
        training_labels = [
            tl for tl in self.training_labels if tl.name == label and tl.order == order
        ]
        for training_label in training_labels:
            assert len(training_label.training_token_idxs) == len(order)
        return training_labels


@dataclass
class DocumentPieceList:
    """Document pieces tokenized for a specific language model.

    Pieces may form a consecutive document or be sampled from a corpus.

    pieces: the document pieces in their current order.
    lm_name: the LM identifier, e.g. "Qwen/Qwen3-4B".
    assigned_training_labels_and_orders: label/order combinations assigned
        to this collection, or an empty set for unannotated data. This
        metadata is maintained by callers and is not recomputed from pieces.
    """

    pieces: list[DocumentPiece]
    lm_name: str
    assigned_training_labels_and_orders: set[tuple[str, tuple[int, ...]]] = field(
        default_factory=set
    )

    def merge(self, other: "DocumentPieceList") -> None:
        """Append another list's pieces and union its label/order metadata in place.

        Document pieces are shared with the other list rather than copied.
        Raise ValueError without modifying this list if the LM names differ.
        """
        if self.lm_name != other.lm_name:
            raise ValueError(
                "Only document piece lists from the same language model can be merged."
            )
        self.pieces.extend(other.pieces)
        self.assigned_training_labels_and_orders.update(
            other.assigned_training_labels_and_orders
        )

    def shuffle(self, rng: Random) -> None:
        """Shuffle pieces in place using rng, leaving label/order metadata unchanged."""
        rng.shuffle(self.pieces)

    def __len__(self) -> int:
        """Return the number of document pieces."""
        return len(self.pieces)
