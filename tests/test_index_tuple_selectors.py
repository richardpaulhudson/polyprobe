# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from itertools import combinations_with_replacement

import pytest
import torch
from torch import Tensor

from polyprobe.document import DocumentPiece, DocumentPieceList
from polyprobe.index_tuple_selectors.causal_combinatorial import (
    CausalCombinatorialIndexTupleSelector,
)


@pytest.mark.parametrize("arity", [1, 2, 3])
def test_causal_combinatorial_index_tuple_selector(
    german_switched: DocumentPieceList, arity: int
) -> None:
    piece: DocumentPiece = german_switched.pieces[0]
    selector: CausalCombinatorialIndexTupleSelector = (
        CausalCombinatorialIndexTupleSelector()
    )
    actual: Tensor = selector.get_index_tuples(piece, arity)
    num_tokens: int = piece.input_ids.shape[1]
    expected_rows: list[tuple[int, ...]] = list(
        combinations_with_replacement(range(num_tokens), arity)
    )
    expected: Tensor = torch.tensor(
        expected_rows,
        dtype=torch.long,
        device=piece.input_ids.device,
    ).reshape(-1, arity)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_causal_combinatorial_index_tuple_selector_single_token(
    german_switched: DocumentPieceList,
) -> None:
    piece: DocumentPiece = deepcopy(german_switched.pieces[0])
    piece.input_ids = piece.input_ids[:, :1]
    selector: CausalCombinatorialIndexTupleSelector = (
        CausalCombinatorialIndexTupleSelector()
    )

    actual: Tensor = selector.get_index_tuples(piece, arity=3)
    expected: Tensor = torch.tensor(
        [[0, 0, 0]], dtype=torch.long, device=piece.input_ids.device
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("arity", [1, 2, 3])
def test_causal_combinatorial_index_tuple_selector_empty_piece(
    german_switched: DocumentPieceList, arity: int
) -> None:
    piece: DocumentPiece = deepcopy(german_switched.pieces[0])
    piece.input_ids = piece.input_ids[:, :0]
    selector: CausalCombinatorialIndexTupleSelector = (
        CausalCombinatorialIndexTupleSelector()
    )

    actual: Tensor = selector.get_index_tuples(piece, arity)
    expected: Tensor = torch.empty(
        (0, arity), dtype=torch.long, device=piece.input_ids.device
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
