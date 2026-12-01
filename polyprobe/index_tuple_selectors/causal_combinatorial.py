# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from polyprobe.document import DocumentPiece
from polyprobe.index_tuple_selectors.index_tuple_selector import IndexTupleSelector


class CausalCombinatorialIndexTupleSelector(IndexTupleSelector):
    """
    Returns all index tuples of the specified arity that combine the token indexes
    within the document piece where indices further left are not greater than
    indices further right, i.e.

    For arity == 1:
        (i,)

    For arity == 2:
        (i, j) where i <= j

    For arity == 3:
        (i, j, k) where i <= j <= k

    """

    def get_index_tuples(self, piece: DocumentPiece, arity: int) -> Tensor:
        input_ids_range = torch.arange(
            piece.input_ids.shape[1], device=piece.input_ids.device
        )
        if arity == 1:
            return input_ids_range.unsqueeze(1)

        all_tuples = torch.cartesian_prod(*[input_ids_range for _ in range(arity)])

        # Keep only canonical unordered tuples with replacement:
        # i0 <= i1 <= i2 <= ...
        mask = torch.ones(
            all_tuples.shape[0],
            dtype=torch.bool,
            device=all_tuples.device,
        )

        for dim in range(arity - 1):
            mask &= all_tuples[:, dim] <= all_tuples[:, dim + 1]

        return all_tuples[mask]
