# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from torch import Tensor

from polyprobe.document import DocumentPiece, DocumentPieceList
from polyprobe.index_tuple_selectors.index_tuple_selector import IndexTupleSelector
from polyprobe.model import DatasetSourceUsage, PolyprobeLabelEvaluation
from polyprobe.training.truthers.truther import Truther


@dataclass
class TrainingDatasetGroup:
    """Train, dev and test document-piece lists used to build training data."""

    train: DocumentPieceList
    dev: DocumentPieceList
    test: DocumentPieceList

    @property
    def all_pieces(self) -> list[DocumentPiece]:
        """Return a new list of all pieces in train, dev, then test order.

        The document pieces themselves are shared with the original splits.
        """
        return self.train.pieces + self.dev.pieces + self.test.pieces


@dataclass(slots=True)
class LabelModelSplit:
    """Prepared data for one label/order combination within a dataset split.

    pieces, index_tuples_list and truths_list are aligned by list position.
    Each index-tuple tensor has shape (num_candidates, arity); its corresponding
    boolean truths tensor has shape (num_candidates,). Candidate counts may
    differ between pieces, including zero for individual pieces.

    num_pos_labels is the total number of positive candidate tuples across
    all pieces, rather than the number of source training labels.
    """

    pieces: list[DocumentPiece]
    index_tuples_list: list[Tensor]
    truths_list: list[Tensor]
    num_pos_labels: int


class LabelModelTrainingData:
    """Prepares train, dev and test candidates and truths for one label and order.

    For each piece, selects candidate LM-token index tuples and passes the matching
    training labels to the truther. Stores the returned truths and candidate
    tuples, including any reduction performed by the truther.

    Every split must retain at least one candidate tuple. Individual splits
    may contain no positive candidates, but at least one positive candidate
    must exist across the three splits.
    """

    train: LabelModelSplit
    dev: LabelModelSplit
    test: LabelModelSplit

    def __init__(
        self,
        index_tuple_selector: IndexTupleSelector,
        truther: Truther,
        training_dataset_group: TrainingDatasetGroup,
        label: str,
        order: tuple[int, ...],
    ) -> None:
        """Build all three splits for the specified label and order.

        Raises ValueError if any split retains no candidates or if no positive
        candidates remain across all splits. Raises RuntimeError if returned
        truths and candidate tensors have incompatible shapes.
        """
        for usage in ("train", "dev", "test"):
            dataset = getattr(training_dataset_group, usage)
            split = self._build_split(
                index_tuple_selector, truther, dataset.pieces, label, order, usage
            )
            setattr(self, usage, split)
        if (
            self.train.num_pos_labels == 0
            and self.dev.num_pos_labels == 0
            and self.test.num_pos_labels == 0
        ):
            raise ValueError(
                f"No pieces with label {label} and order {order} " "found in documents"
            )

    def _build_split(
        self,
        index_tuple_selector: IndexTupleSelector,
        truther: Truther,
        pieces: list[DocumentPiece],
        label: str,
        order: tuple[int, ...],
        usage: str,
    ) -> LabelModelSplit:
        index_tuples_list = []
        truths_list = []

        arity = len(order)
        for piece_idx, piece in enumerate(pieces):
            training_labels = piece.get_training_labels(label, order)

            index_tuples = index_tuple_selector.get_index_tuples(piece, arity)

            truths, index_tuples = truther.get_truths(
                piece,
                index_tuples,
                training_labels,
            )

            if truths.ndim != 1:
                raise RuntimeError(
                    f"Building {usage}, expected one-dimensional truths for piece {piece_idx}, "
                    f"but got shape {tuple(truths.shape)}"
                )
            if index_tuples.ndim != 2:
                raise RuntimeError(
                    f"Building {usage}, expected two-dimensional index tuples for piece {piece_idx}, "
                    f"but got shape {tuple(index_tuples.shape)}"
                )
            if index_tuples.shape[1] != arity:
                raise RuntimeError(
                    f"Building {usage}, expected index tuples with arity {arity} for piece {piece_idx}, "
                    f"but got shape {tuple(index_tuples.shape)}"
                )
            if index_tuples.shape[0] != truths.shape[0]:
                raise RuntimeError(
                    f"Building {usage}, piece {piece_idx} has {index_tuples.shape[0]} index tuples "
                    f"but {truths.shape[0]} truths"
                )

            index_tuples_list.append(index_tuples)
            truths_list.append(truths)

        if len(index_tuples_list) != len(pieces):
            raise RuntimeError(
                f"Building {usage}, expected one index-tuple tensor per document piece: "
                f"pieces={len(pieces)}, "
                f"index tensors={len(index_tuples_list)}"
            )

        if len(truths_list) != len(pieces):
            raise RuntimeError(
                f"Building {usage}, expected one truth tensor per document piece: "
                f"pieces={len(pieces)}, "
                f"truth tensors={len(truths_list)}"
            )

        if sum(t.shape[0] for t in index_tuples_list) == 0:
            raise ValueError("At least one index-tuple tensor is required")

        return LabelModelSplit(
            pieces=pieces,
            index_tuples_list=index_tuples_list,
            truths_list=truths_list,
            num_pos_labels=sum(int(truths.sum().item()) for truths in truths_list),
        )

    @property
    def splits(self) -> dict[DatasetSourceUsage, LabelModelSplit]:
        """Return a new mapping from split names to the existing split objects."""
        return {"train": self.train, "dev": self.dev, "test": self.test}


@dataclass
class HeadModelDataWrapper:
    """Holds a head model's evaluation, weights and non-improvement counter."""

    evaluation: PolyprobeLabelEvaluation
    evaluations_without_improvement: int
    weights: Tensor
