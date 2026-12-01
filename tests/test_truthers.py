# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from polyprobe.document import (
    DocumentPiece,
    DocumentPieceList,
    MatchedTrainingToken,
    TrainingLabel,
)
from polyprobe.registry import PolyprobeRegistry


@pytest.mark.parametrize(
    "label, piece_no, order, present, reduced_index_tuple_len, positive_truth_idxs",
    [
        ("nsubj", 0, (1, 0), True, 27, [19]),
        ("nsubj", 0, (0, 1), False, 28, None),
        ("obj", 0, (1, 0), False, 28, None),
        ("obj", 0, (0, 1), True, 27, [8]),
        ("nsubj", 1, (1, 0), False, 28, None),
        ("nsubj", 1, (0, 1), True, 27, [8]),
        ("obj", 1, (1, 0), True, 27, [19]),
        ("obj", 1, (0, 1), False, 28, None),
    ],
)
def test_truthers_general(
    german_switched: DocumentPieceList,
    registry: PolyprobeRegistry,
    label: str,
    piece_no: int,
    order: tuple[int, ...],
    present: bool,
    reduced_index_tuple_len: int,
    positive_truth_idxs: list[int] | None,
) -> None:
    """
    Test behaviour shared by all truthers.
    """
    truther = registry.get_truther_type("LastToLastTruther")(neutralize=True)  # type: ignore[call-arg]
    index_tuple_selector = registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )()
    piece = german_switched.pieces[piece_no]
    index_tuples = index_tuple_selector.get_index_tuples(piece, 2)
    truths, reduced_index_tuples = truther.get_truths(
        piece, index_tuples, piece.get_training_labels(label, order)
    )
    assert reduced_index_tuples.shape == (reduced_index_tuple_len, 2)
    assert present == (sum(truths) > 0)
    if present:
        for truth_idx in range(truths.shape[0]):
            assert truths[truth_idx] == (
                1 if truth_idx in cast(list[int], positive_truth_idxs) else 0
            )
    else:
        assert sum(truths.float()) == 0.0


@pytest.mark.parametrize(
    "truther_name, truther_kwargs, label, order, reduced_index_tuple_len, positive_truth_idxs",
    [
        ("LastToLastTruther", {"neutralize": True}, "nsubj", (0, 1), 73, [21]),
        ("LastToLastTruther", {"neutralize": True}, "obj", (1, 0), 64, [42]),
        ("LastToLastTruther", {"neutralize": False}, "nsubj", (0, 1), 78, [26]),
        ("LastToLastTruther", {"neutralize": False}, "obj", (1, 0), 78, [56]),
        (
            "AllToAllTruther",
            {},
            "nsubj",
            (0, 1),
            78,
            [14, 15, 16, 24, 25, 26],
        ),
        (
            "AllToAllTruther",
            {},
            "obj",
            (1, 0),
            78,
            [37, 38, 39, 40, 41, 45, 46, 47, 48, 49, 52, 53, 54, 55, 56],
        ),
        (
            "AllToLastTruther",
            {"neutralize": True},
            "nsubj",
            (0, 1),
            75,
            [21, 22, 23],
        ),
        (
            "AllToLastTruther",
            {"neutralize": True},
            "obj",
            (1, 0),
            68,
            [42, 43, 44, 45, 46],
        ),
        (
            "AllToLastTruther",
            {},
            "nsubj",
            (0, 1),
            78,
            [24, 25, 26],
        ),
        (
            "AllToLastTruther",
            {"neutralize": False},
            "obj",
            (1, 0),
            78,
            [52, 53, 54, 55, 56],
        ),
        (
            "LastToAllTruther",
            {"neutralize": True},
            "nsubj",
            (0, 1),
            74,
            [14, 22],
        ),
        (
            "LastToAllTruther",
            {"neutralize": True},
            "obj",
            (1, 0),
            66,
            [37, 41, 44],
        ),
        (
            "LastToAllTruther",
            {},
            "nsubj",
            (0, 1),
            78,
            [16, 26],
        ),
        (
            "LastToAllTruther",
            {},
            "obj",
            (1, 0),
            78,
            [41, 49, 56],
        ),
        (
            "SubwordTruther",
            {},
            "_subword",
            (0, 1),
            78,
            [13, 34, 43, 64, 69, 73, 76],
        ),
    ],
)
def test_truthers_specific(
    english_nonsense: DocumentPieceList,
    registry: PolyprobeRegistry,
    truther_name: str,
    truther_kwargs: dict[str, Any],
    label: str,
    order: tuple[int, ...],
    reduced_index_tuple_len: int,
    positive_truth_idxs: list[int],
) -> None:
    """
    Test behaviour specific to individual truthers. The
    behaviour is consistent enough that the differences can be parametrised.
    """
    truther = registry.get_truther_type(truther_name)(**truther_kwargs)
    index_tuple_selector = registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )()
    piece = english_nonsense.pieces[0]
    index_tuples = index_tuple_selector.get_index_tuples(piece, 2)
    truths, reduced_index_tuples = truther.get_truths(
        piece, index_tuples, piece.get_training_labels(label, order)
    )
    assert sum(truths) > 0
    assert reduced_index_tuples.shape == (reduced_index_tuple_len, 2)
    assert torch.where(truths)[0].tolist() == positive_truth_idxs


DIRECT_TRUTHERS = [
    "AllToAllTruther",
    "LastToLastTruther",
    "LastToAllTruther",
    "AllToLastTruther",
]
ALL_TRUTHERS = DIRECT_TRUTHERS + ["RandomTruther", "SubwordTruther"]


def _piece(
    mapping: dict[int, list[int]], *, text: str = "Dogs run.", identifier: str = "s1"
) -> DocumentPiece:
    tokens = {
        idx: MatchedTrainingToken(
            idx=idx,
            training_offsets=(position * 2, position * 2 + 1),
            matching_lm_token_idxs=lm_indices,
        )
        for position, (idx, lm_indices) in enumerate(mapping.items())
    }
    return cast(
        DocumentPiece,
        SimpleNamespace(text=text, identifier=identifier, training_tokens=tokens),
    )


def _label(indices: tuple[int, ...]) -> TrainingLabel:
    return TrainingLabel(
        name="relation", training_token_idxs=indices, order=tuple(range(len(indices)))
    )


def _assert_result(
    truths: Tensor,
    retained: Tensor,
    expected_rows: list[list[int]],
    expected: list[bool],
) -> None:
    assert truths.dtype == torch.bool
    assert truths.ndim == 1
    assert truths.shape[0] == retained.shape[0]
    assert truths.device == retained.device
    torch.testing.assert_close(
        retained, retained.new_tensor(expected_rows).reshape(-1, 2)
    )
    torch.testing.assert_close(truths, truths.new_tensor(expected))


@pytest.mark.parametrize(
    "name, positive_rows, neutralize",
    [
        ("AllToAllTruther", [0, 1, 3, 4], False),
        ("LastToLastTruther", [0], True),
        ("LastToLastTruther", [0], False),
        ("LastToAllTruther", [0, 4], True),
        ("LastToAllTruther", [0, 4], False),
        ("AllToLastTruther", [0, 3], True),
        ("AllToLastTruther", [0, 3], False),
    ],
)
def test_direct_truthers_use_token_ids_not_dictionary_positions(
    registry: PolyprobeRegistry, name: str, positive_rows: list[int], neutralize: bool
) -> None:
    # Sparse IDs inserted in reverse order expose both list-index assumptions.
    piece = _piece({20: [4, 5], 10: [1, 2]})
    candidates = torch.tensor([[2, 5], [1, 4], [0, 6], [2, 4], [1, 5]])
    before = candidates.clone()
    truths, retained = registry.get_truther_type(name)(  # type: ignore[call-arg]
        neutralize=neutralize
    ).get_truths(piece, candidates, [_label((10, 20))])
    kept_rows = [i for i in range(5) if not neutralize or i == 2 or i in positive_rows]
    _assert_result(
        truths,
        retained,
        [candidates[i].tolist() for i in kept_rows],
        [i in positive_rows for i in kept_rows],
    )
    torch.testing.assert_close(candidates, before)


@pytest.mark.parametrize(
    "name, expected_rows, expected_truths",
    [
        (
            "LastToLastTruther",
            [[2, 4], [1, 3], [0, 5]],
            [True, True, False],
        ),
        (
            "LastToAllTruther",
            [[2, 4], [1, 3], [0, 5], [1, 4]],
            [True, True, False, True],
        ),
        (
            "AllToLastTruther",
            [[2, 4], [1, 3], [0, 5], [2, 3]],
            [True, True, False, True],
        ),
    ],
)
@pytest.mark.parametrize("reverse_labels", [False, True])
def test_positive_candidates_survive_other_labels_neutralization(
    registry: PolyprobeRegistry,
    name: str,
    expected_rows: list[list[int]],
    expected_truths: list[bool],
    reverse_labels: bool,
) -> None:
    piece = _piece({0: [1], 1: [1, 2], 2: [3], 3: [3, 4]})
    labels = [_label((0, 2)), _label((1, 3))]
    if reverse_labels:
        labels.reverse()
    candidates = torch.tensor([[2, 4], [1, 3], [0, 5], [2, 3], [1, 4]])
    truths, retained = registry.get_truther_type(name)(neutralize=True).get_truths(  # type: ignore[call-arg]
        piece, candidates, labels
    )
    _assert_result(truths, retained, expected_rows, expected_truths)


@pytest.mark.parametrize("name", DIRECT_TRUTHERS)
def test_multiple_labels_can_map_to_one_candidate(
    registry: PolyprobeRegistry, name: str
) -> None:
    # Two distinct training-token pairs share a single LM-token pair.
    piece = _piece({0: [1], 1: [1], 2: [3]})
    truths, retained = registry.get_truther_type(name)().get_truths(
        piece, torch.tensor([[1, 3]]), [_label((0, 2)), _label((1, 2))]
    )
    _assert_result(truths, retained, [[1, 3]], [True])


@pytest.mark.parametrize("name", ALL_TRUTHERS)
@pytest.mark.parametrize("empty_candidates", [False, True])
def test_no_labels_and_no_training_tokens(
    registry: PolyprobeRegistry, name: str, empty_candidates: bool
) -> None:
    candidates = (
        torch.empty((0, 2), dtype=torch.long)
        if empty_candidates
        else torch.tensor([[0, 1], [1, 2]])
    )
    truths, retained = registry.get_truther_type(name)().get_truths(
        _piece({}), candidates, []
    )
    assert truths.dtype == torch.bool
    assert truths.shape == (candidates.shape[0],)
    assert not truths.any()
    assert truths.device == candidates.device
    torch.testing.assert_close(retained, candidates)


@pytest.mark.parametrize("name", ALL_TRUTHERS)
def test_duplicate_candidates_rejected(registry: PolyprobeRegistry, name: str) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        registry.get_truther_type(name)().get_truths(
            _piece({}), torch.tensor([[0, 1], [0, 1]]), []
        )


@pytest.mark.parametrize("name", ALL_TRUTHERS)
def test_label_arity_mismatch_rejected(registry: PolyprobeRegistry, name: str) -> None:
    with pytest.raises(ValueError, match="arity"):
        registry.get_truther_type(name)().get_truths(
            _piece({0: [0]}), torch.tensor([[0, 1]]), [_label((0,))]
        )


@pytest.mark.parametrize("name", DIRECT_TRUTHERS)
def test_direct_truthers_require_all_label_combinations_as_candidates(
    registry: PolyprobeRegistry, name: str
) -> None:
    # Even last-to-last truthers require the nonpositive combination (1, 3).
    with pytest.raises(ValueError, match="does not correspond to an index tuple"):
        registry.get_truther_type(name)().get_truths(
            _piece({0: [1, 2], 1: [3]}), torch.tensor([[2, 3]]), [_label((0, 1))]
        )


@pytest.mark.parametrize("count", [0, 3, 12])
def test_random_truther_positive_count_reproducibility_and_rng_isolation(
    registry: PolyprobeRegistry, count: int
) -> None:
    candidates = torch.tensor([[i, i + 1] for i in range(12)])
    labels = [_label((0, 1)) for _ in range(count)]
    piece = _piece({})
    truther = registry.get_truther_type("RandomTruther")()
    state = torch.random.get_rng_state().clone()
    truths, retained = truther.get_truths(piece, candidates, labels)
    repeated, repeated_candidates = truther.get_truths(piece, candidates, labels)
    fresh, _ = registry.get_truther_type("RandomTruther")().get_truths(
        piece, candidates, labels
    )
    assert truths.dtype == torch.bool
    assert truths.shape == (12,)
    assert int(truths.sum().item()) == count
    torch.testing.assert_close(retained, candidates)
    torch.testing.assert_close(repeated_candidates, candidates)
    torch.testing.assert_close(truths, repeated)
    torch.testing.assert_close(truths, fresh)
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize(
    "text, identifier",
    [("Cats run.", "s1"), ("Dogs run.", "s2")],
)
def test_random_truther_draw_depends_on_piece_and_is_independent_of_call_order(
    registry: PolyprobeRegistry, text: str, identifier: str
) -> None:
    first = _piece({}, text="Dogs run.", identifier="s1")
    second = _piece({}, text=text, identifier=identifier)
    candidates = torch.tensor([[i, i + 1] for i in range(32)])
    labels = [_label((i, i + 1)) for i in range(8)]
    truther_type = registry.get_truther_type("RandomTruther")

    forward = truther_type()
    first_mask, _ = forward.get_truths(first, candidates, labels)
    second_mask, _ = forward.get_truths(second, candidates, labels)
    assert not torch.equal(first_mask, second_mask)

    reverse = truther_type()
    second_again, _ = reverse.get_truths(second, candidates, labels)
    first_again, _ = reverse.get_truths(first, candidates, labels)
    torch.testing.assert_close(first_again, first_mask)
    torch.testing.assert_close(second_again, second_mask)


def test_random_truther_rejects_more_labels_than_candidates(
    registry: PolyprobeRegistry,
) -> None:
    # Regression for the explicit capacity check: the uploaded random(2).py
    # silently truncates instead, so this test fails until that check is added.
    with pytest.raises(ValueError):
        registry.get_truther_type("RandomTruther")().get_truths(
            _piece({}), torch.tensor([[0, 1]]), [_label((0, 1)), _label((0, 1))]
        )


def test_subword_marks_only_adjacent_indices_within_each_training_token(
    registry: PolyprobeRegistry,
) -> None:
    piece = _piece({0: [0, 1, 2], 1: [3, 4], 2: [5]})
    candidates = torch.tensor([[2, 3], [3, 4], [0, 2], [4, 5], [1, 2], [0, 1]])
    truths, retained = registry.get_truther_type("SubwordTruther")().get_truths(
        piece, candidates, []
    )
    _assert_result(
        truths, retained, candidates.tolist(), [False, True, False, False, True, True]
    )


@pytest.mark.parametrize("name", DIRECT_TRUTHERS)
def test_direct_truthers_reject_subword_label(
    registry: PolyprobeRegistry, name: str
) -> None:
    with pytest.raises(ValueError, match="cannot process label"):
        registry.get_truther_type(name)().check_label_and_order("_subword", (0, 1))


@pytest.mark.parametrize(
    "label, order", [("relation", (0, 1)), ("_subword", (1, 0)), ("_subword", (0,))]
)
def test_subword_rejects_unsupported_label_or_order(
    registry: PolyprobeRegistry, label: str, order: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="cannot process label"):
        registry.get_truther_type("SubwordTruther")().check_label_and_order(
            label, order
        )


def test_subword_accepts_supported_label_and_order(registry: PolyprobeRegistry) -> None:
    registry.get_truther_type("SubwordTruther")().check_label_and_order(
        "_subword", (0, 1)
    )
