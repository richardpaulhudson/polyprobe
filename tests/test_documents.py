# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from random import Random

import pytest
import torch

from polyprobe.document import (
    DocumentPiece,
    DocumentPieceList,
    MatchedTrainingToken,
    TrainingLabel,
)


def _piece(identifier: str = "piece") -> DocumentPiece:
    return DocumentPiece(
        text="Dogs run.",
        input_ids=torch.tensor([[10, 11, 12, 13]]),
        lm_offsets=[(0, 2), (2, 4), (5, 8), (8, 9)],
        identifier=identifier,
        training_tokens={
            7: MatchedTrainingToken(7, (0, 4), [0, 1]),
            12: MatchedTrainingToken(12, (5, 8), [2]),
        },
        training_labels={TrainingLabel("nsubj", (7, 12), (0, 1))},
    )


def test_label_filter_matches_name_and_order() -> None:
    piece = _piece()
    first = TrainingLabel("nsubj", (7, 12), (0, 1))
    second = TrainingLabel("nsubj", (2, 7), (0, 1))
    piece.training_labels = {
        first,
        second,
        TrainingLabel("obj", (7, 12), (0, 1)),
        TrainingLabel("nsubj", (7, 12), (1, 0)),
    }
    assert set(piece.get_training_labels("nsubj", (0, 1))) == {first, second}
    assert piece.get_training_labels("missing", (0, 1)) == []
    assert len(piece.training_labels) == 4


def test_label_filter_rejects_matching_label_with_inconsistent_arity() -> None:
    piece = _piece()
    piece.training_labels = {TrainingLabel("nsubj", (7,), (0, 1))}
    with pytest.raises(AssertionError):
        piece.get_training_labels("nsubj", (0, 1))


def test_merge_appends_pieces_and_unions_metadata() -> None:
    first, second = _piece("first"), _piece("second")
    left = DocumentPieceList([first], "test-lm", {("nsubj", (0, 1))})
    right = DocumentPieceList([second], "test-lm", {("nsubj", (0, 1)), ("obj", (1, 0))})
    left.merge(right)
    assert len(left) == 2
    assert left.pieces[0] is first
    assert left.pieces[1] is second
    assert left.assigned_training_labels_and_orders == {
        ("nsubj", (0, 1)),
        ("obj", (1, 0)),
    }
    assert len(right) == 1
    assert right.pieces[0] is second
    assert right.assigned_training_labels_and_orders == {
        ("nsubj", (0, 1)),
        ("obj", (1, 0)),
    }


def test_merge_different_models_leaves_destination_unchanged() -> None:
    first = _piece("first")
    left = DocumentPieceList([first], "first-lm", {("nsubj", (0, 1))})
    right = DocumentPieceList([_piece("second")], "second-lm", {("obj", (1, 0))})
    with pytest.raises(ValueError, match="same language model"):
        left.merge(right)
    assert len(left) == 1
    assert left.pieces[0] is first
    assert left.lm_name == "first-lm"
    assert left.assigned_training_labels_and_orders == {("nsubj", (0, 1))}


def test_shuffle_is_reproducible_and_preserves_pieces_and_metadata() -> None:
    pieces = [_piece(str(i)) for i in range(8)]
    metadata = {("nsubj", (0, 1))}
    first = DocumentPieceList(list(pieces), "test-lm", set(metadata))
    second = DocumentPieceList(list(pieces), "test-lm", set(metadata))
    rng = Random(47)
    initial_state = rng.getstate()
    first.shuffle(rng)
    second.shuffle(Random(47))
    assert [p.identifier for p in first.pieces] == [p.identifier for p in second.pieces]
    assert {id(p) for p in first.pieces} == {id(p) for p in pieces}
    assert len(first) == len(pieces)
    assert first.assigned_training_labels_and_orders == metadata
    assert second.assigned_training_labels_and_orders == metadata
    assert rng.getstate() != initial_state


def test_document_piece_defaults_are_independent() -> None:
    first = DocumentPiece("a", torch.tensor([[1]]), [(0, 1)], "first")
    second = DocumentPiece("b", torch.tensor([[2]]), [(0, 1)], "second")
    first.training_tokens[0] = MatchedTrainingToken(0, (0, 1), [0])
    first.training_labels.add(TrainingLabel("word", (0,), (0,)))
    assert second.training_tokens == {}
    assert second.training_labels == set()


def test_document_piece_list_metadata_defaults_are_independent() -> None:
    first = DocumentPieceList([], "test-lm")
    second = DocumentPieceList([], "test-lm")
    first.assigned_training_labels_and_orders.add(("nsubj", (0, 1)))
    assert second.assigned_training_labels_and_orders == set()


@pytest.mark.parametrize("indices, expected", [([2], 2), ([0, 1, 2], 2), ([4, 7], 7)])
def test_last_matching_lm_token_idx(indices: list[int], expected: int) -> None:
    token = MatchedTrainingToken(0, (0, 4), indices)
    assert token.last_matching_lm_token_idx == expected
