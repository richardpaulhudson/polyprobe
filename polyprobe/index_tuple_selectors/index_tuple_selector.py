# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

from torch import Tensor

from polyprobe.document import DocumentPiece


class IndexTupleSelector(ABC):
    """A document piece is encoded with zero-indexed tokens. An index tuple selector
    returns a list of index tuples, all of which must have the same arity, to
    be investigated by a suitable probe."""

    @abstractmethod
    def get_index_tuples(self, piece: DocumentPiece, arity: int) -> Tensor:
        """
        arity — the arity of the returned index tuples. Implementations may not necessarily
                support all values and may raise an exception if the specified arity does
                not correspond to what they are able to return.
        """
