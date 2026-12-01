# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch import Tensor

from polyprobe.document import DocumentPiece, DocumentPieceList, TrainingLabel
from polyprobe.index_tuple_selectors.index_tuple_selector import IndexTupleSelector
from polyprobe.training.config import TrainingDatasetSourceConfig
from polyprobe.training.training_data import (
    LabelModelTrainingData,
    TrainingDatasetGroup,
)
from polyprobe.training.truthers.truther import Truther

LABEL = "nsubj"
ORDER = (0, 1)


@dataclass
class _Piece:
    labels: list[TrainingLabel]
    candidates: Tensor
    truths: Tensor
    retained: Tensor
    label_calls: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)

    def get_training_labels(
        self, label: str, order: tuple[int, ...]
    ) -> list[TrainingLabel]:
        self.label_calls.append((label, order))
        return [
            entry
            for entry in self.labels
            if entry.name == label and entry.order == order
        ]

    def as_document(self) -> DocumentPiece:
        return cast(DocumentPiece, self)


class _Selector:
    def __init__(self) -> None:
        self.calls: list[tuple[DocumentPiece, int]] = []

    def get_index_tuples(self, piece: DocumentPiece, arity: int) -> Tensor:
        self.calls.append((piece, arity))
        return cast(_Piece, piece).candidates


class _Truther:
    def __init__(self) -> None:
        self.calls: list[tuple[DocumentPiece, Tensor, list[TrainingLabel]]] = []

    def get_truths(
        self,
        piece: DocumentPiece,
        index_tuples: Tensor,
        training_labels: list[TrainingLabel],
    ) -> tuple[Tensor, Tensor]:
        self.calls.append((piece, index_tuples, training_labels))
        data = cast(_Piece, piece)
        return data.truths, data.retained


def _piece(positive: bool = True) -> _Piece:
    candidates = torch.tensor([[0, 1], [0, 2], [1, 2]])
    labels = [
        TrainingLabel(name=LABEL, training_token_idxs=(0, 1), order=ORDER),
        TrainingLabel(name="obj", training_token_idxs=(0, 1), order=ORDER),
        TrainingLabel(name=LABEL, training_token_idxs=(0, 1), order=(1, 0)),
    ]
    return _Piece(
        labels, candidates, torch.tensor([positive, False]), candidates[[0, 2]]
    )


def _dataset(pieces: list[_Piece]) -> DocumentPieceList:
    return cast(
        DocumentPieceList,
        SimpleNamespace(pieces=[piece.as_document() for piece in pieces]),
    )


def _group(
    train: list[_Piece], dev: list[_Piece], test: list[_Piece]
) -> TrainingDatasetGroup:
    return TrainingDatasetGroup(_dataset(train), _dataset(dev), _dataset(test))


def _build(
    group: TrainingDatasetGroup,
    selector: _Selector | None = None,
    truther: _Truther | None = None,
) -> LabelModelTrainingData:
    return LabelModelTrainingData(
        cast(IndexTupleSelector, selector if selector is not None else _Selector()),
        cast(Truther, truther if truther is not None else _Truther()),
        group,
        LABEL,
        ORDER,
    )


def test_builds_splits_with_filtered_labels_reduced_candidates_and_positive_counts() -> (
    None
):
    train = [_piece(), _piece(False)]
    dev = [_piece(), _piece()]
    test = [_piece(False), _piece()]
    group = _group(train, dev, test)
    selector = _Selector()
    truther = _Truther()
    data = _build(group, selector, truther)

    assert set(data.splits) == {"train", "dev", "test"}
    # Check identity explicitly: dataclass equality involving tensors is ambiguous.
    assert data.splits["train"] is data.train
    assert data.splits["dev"] is data.dev
    assert data.splits["test"] is data.test
    for split, originals, dataset, expected_count in (
        (data.train, train, group.train, 1),
        (data.dev, dev, group.dev, 2),
        (data.test, test, group.test, 1),
    ):
        assert split.pieces is dataset.pieces
        assert len(split.index_tuples_list) == len(originals)
        assert len(split.truths_list) == len(originals)
        assert split.num_pos_labels == expected_count
        for i, original in enumerate(originals):
            torch.testing.assert_close(split.index_tuples_list[i], original.retained)
            torch.testing.assert_close(split.truths_list[i], original.truths)
            assert original.candidates.shape[0] == 3
            assert split.index_tuples_list[i].shape[0] == 2
            assert original.label_calls == [(LABEL, ORDER)]

    all_originals = train + dev + test
    assert len(selector.calls) == len(all_originals)
    assert len(truther.calls) == len(all_originals)
    for original, selection, truth_call in zip(
        all_originals, selector.calls, truther.calls
    ):
        selected_piece, arity = selection
        truth_piece, supplied_candidates, supplied_labels = truth_call
        assert selected_piece is original.as_document()
        assert truth_piece is original.as_document()
        assert arity == len(ORDER)
        assert supplied_candidates is original.candidates
        assert supplied_labels == [original.labels[0]]


@pytest.mark.parametrize("positive_split", [0, 1, 2])
def test_only_one_split_needs_positive_examples(positive_split: int) -> None:
    pieces = [_piece(i == positive_split) for i in range(3)]
    data = _build(_group([pieces[0]], [pieces[1]], [pieces[2]]))
    assert [
        data.train.num_pos_labels,
        data.dev.num_pos_labels,
        data.test.num_pos_labels,
    ] == [int(i == positive_split) for i in range(3)]


def test_no_positive_examples_anywhere_raises() -> None:
    with pytest.raises(ValueError, match="No pieces with label nsubj"):
        _build(_group([_piece(False)], [_piece(False)], [_piece(False)]))


@pytest.mark.parametrize(
    "truths, retained, message",
    [
        (
            torch.tensor([[True, False]]),
            torch.tensor([[0, 1], [1, 2]]),
            "one-dimensional truths",
        ),
        (torch.tensor([True]), torch.tensor([0, 1]), "two-dimensional index tuples"),
        (torch.tensor([True]), torch.tensor([[0, 1, 2]]), "arity 2"),
        (
            torch.tensor([True, False]),
            torch.tensor([[0, 1]]),
            "1 index tuples but 2 truths",
        ),
    ],
)
def test_invalid_truther_output_raises_with_split_and_piece_context(
    truths: Tensor, retained: Tensor, message: str
) -> None:
    malformed = _piece()
    malformed.truths = truths
    malformed.retained = retained
    # Fail on the second dev piece so both reported indices are meaningful.
    with pytest.raises(RuntimeError) as exc:
        _build(_group([_piece()], [_piece(), malformed], [_piece()]))
    assert "Building dev" in str(exc.value)
    assert "piece 1" in str(exc.value)
    assert message in str(exc.value)


@pytest.mark.parametrize("empty_dataset", [False, True])
def test_entirely_candidate_free_split_raises(empty_dataset: bool) -> None:
    empty_piece = _piece()
    empty_piece.truths = torch.empty(0, dtype=torch.bool)
    empty_piece.retained = torch.empty((0, 2), dtype=torch.long)
    test_pieces = [] if empty_dataset else [empty_piece]
    with pytest.raises(ValueError, match="At least one index-tuple tensor is required"):
        _build(_group([_piece()], [_piece()], test_pieces))


def test_empty_piece_allowed_when_split_has_other_candidates() -> None:
    empty_piece = _piece()
    empty_piece.truths = torch.empty(0, dtype=torch.bool)
    empty_piece.retained = torch.empty((0, 2), dtype=torch.long)
    data = _build(_group([empty_piece, _piece()], [_piece()], [_piece()]))
    assert len(data.train.pieces) == 2
    assert len(data.train.index_tuples_list) == 2
    assert len(data.train.truths_list) == 2
    assert data.train.index_tuples_list[0].shape == (0, 2)
    assert data.train.truths_list[0].shape == (0,)
    assert data.train.num_pos_labels == 1


def test_all_pieces_preserves_split_order_and_does_not_mutate_sources() -> None:
    pieces = [_piece() for _ in range(4)]
    group = _group(pieces[:2], pieces[2:3], pieces[3:])
    combined = group.all_pieces
    assert len(combined) == 4
    assert all(
        actual is expected.as_document() for actual, expected in zip(combined, pieces)
    )
    combined.clear()
    assert len(group.train.pieces) == 2
    assert len(group.dev.pieces) == 1
    assert len(group.test.pieces) == 1
    assert len(group.all_pieces) == 4


def test_training_config_qualifies_each_dataset_with_the_configured_source() -> None:
    config = TrainingDatasetSourceConfig(
        dataset_identifiers=["first", "second", "first"],
        dataset_source_name="CustomSource",
        labels=["nsubj"],
    )
    assert config.get_dataset_descriptions() == {
        ("CustomSource", "first"),
        ("CustomSource", "second"),
    }
