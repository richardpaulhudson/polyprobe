# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from polyprobe.activations import ActivationStore, ActivationType

logger = logging.getLogger(__name__)


class ProbeComponent(ABC):
    """
    A probe component supplies part of the material for probing. If multiple probe
    components are specified, their outputs are concatenated. All probe components
    used together must process index tuples with the same arity.
    """

    @classmethod
    def check_arity(cls, arity: int) -> None:
        """An implementation should override this method and raise a ValueError
        if it is unable to process index tuples with the specified arity.
        """

    @classmethod
    def check_lm_architecture(cls, lm_architecture: str | None) -> None:
        """An implementation should override this method, call super().check_lm_architecture(),
        and raise a ValueError if it is unsuitable for the specified LM architecture.
        """
        if lm_architecture is None:
            raise ValueError("LMEncoder.lm_architecture is None.")

    @abstractmethod
    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        """Returns the last-dimension width of the tensors outputted
        from the implementation.
        """

    @abstractmethod
    def get_element_size(self, activation_store: ActivationStore) -> int:
        """Returns the element size in bytes of the tensors outputted
        from the implementation.
        """

    @classmethod
    @abstractmethod
    def get_required_activation_types(self) -> set[ActivationType]:
        """Specifies the activations this probe component requires to be gathered from each head."""

    @abstractmethod
    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        """
        Returns a tensor of shape [num_heads, total_num_index_tuples, vector_size]
        where the vector_size dimension contains the information from each
        head for this probe component.

        The returned tensor must be on CPU; for memory management reasons, it may not retain any references
            to the tensors within *activation_store*.

        activation_store: encompasses the activations generated at each head during the encoding of each document piece by the LM.
        index_tuples_list: a list of tensors of shape [num_tuples, arity] specifying the the index tuples to process.
        """

    def get_positions(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        index_tuple_index: int,
        device: torch.device,
    ) -> Tensor:
        """Returns a tensor containing all the positions in *activation_store* corresponding to the *index_tuple_index*
        position within the index tuples within the members of *index_tuple_list*.
        """
        return torch.cat(
            [
                (
                    activation_store.piece_offsets[piece_idx]
                    + index_tuples[:, index_tuple_index]
                ).to(device=device, dtype=torch.long)
                for piece_idx, index_tuples in enumerate(index_tuples_list)
            ],
            dim=0,
        )
