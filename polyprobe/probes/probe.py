# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import abstractmethod

import torch
from torch import Tensor, nn

from polyprobe.activations import ActivationStore, ActivationType
from polyprobe.probe_components.probe_component import ProbeComponent

logger = logging.getLogger(__name__)


class Probe(nn.Module):
    """
    A probe is a simple model that is applied to the defined index tuples for each
    document piece to search for index tuples that correspond to a labelled feature.
    Both during training and during inference, Aa probe is typically applied
    at multiple heads in parallel.
    """

    def __init__(
        self,
        components: list[ProbeComponent],
        heads: list[int] | tuple[int, int],
        head_infos: list[tuple[int, int]],
        device: torch.device,
        *,
        weights: Tensor | None = None,
        seed: int | None = None,
    ):
        """
        components: the list of probe components providing the input to probe.
        heads:  either a list of head indices, or a (start, end) range of head indices which is
            converted to a list of head indices before being copied to *self*.
        head_infos: a list of (<layer no>, <head no>) tuples describing the head at each head index.
        weights: the weights, if a probe is being instantiated for inference, or *None* if the weights have still to be trained.
        seed: required for reproducibility when weights are initialised within a neural probe during training.
        """
        super().__init__()
        if not components:
            raise ValueError("No probe components were specified.")
        if len([type(c) for c in components]) != len({type(c) for c in components}):
            raise ValueError("There is one or more duplicate probe components.")
        self.components = components
        self.device = device
        if type(heads) is list:
            self.heads: list[int] = heads
        else:
            self.heads = list(range(heads[0], heads[1]))
        self.num_heads = len(self.heads)
        self.head_infos = head_infos
        if weights is not None:
            assert weights.shape[0] == self.num_heads
        self.weights: nn.Parameter | None = (
            nn.Parameter(weights.to(self.device)) if weights is not None else None
        )
        self.seed = seed

    def get_total_component_input_dimension(
        self, activation_store: ActivationStore
    ) -> int:
        """Returns the total element width of all the features required from the activation store by the
        probe components.
        """
        return sum(pc.get_output_dimension(activation_store) for pc in self.components)

    def get_total_component_byte_width(self, activation_store: ActivationStore) -> int:
        """Returns the total byte width of all the features required from the activation store by the
        probe components.
        """
        return sum(
            pc.get_output_dimension(activation_store)
            * pc.get_element_size(activation_store)
            for pc in self.components
        )

    def get_required_activation_types(self) -> set[ActivationType]:
        """Specifies all activations required by the probe components."""
        return set().union(
            *(pc.get_required_activation_types() for pc in self.components)
        )

    def build_input(
        self, activation_store: ActivationStore, index_tuples_list: list[Tensor]
    ) -> Tensor:
        """Builds the input to forward(), using the probe components to copy the relevant
        data from the activation store for the specified index tuples; if no weights
        exist, creates them; if weights exist, verifies that they match the generated input.
        """
        if len(index_tuples_list) != len(activation_store.piece_offsets) - 1:
            raise ValueError(
                "Length mismatch between activation_store and index_tuples_list."
            )
        if len(index_tuples_list) == 0:
            raise ValueError(
                "No activations have been supplied from which to build input."
            )
        for pc in self.components:
            pc.check_arity(index_tuples_list[0].shape[1])

        input_dim = self.get_total_component_input_dimension(activation_store)
        cursor = 0
        inputs: Tensor = None  # type: ignore[assignment]

        # Make sure to only materialize one component at a time
        for component in self.components:
            component_output = component.build_output(
                activation_store, index_tuples_list, self.heads
            )
            if inputs is None:
                inputs = torch.empty(
                    (
                        self.num_heads,
                        sum(it.shape[0] for it in index_tuples_list),
                        input_dim,
                    ),
                    dtype=component_output.dtype,
                    device=component_output.device,
                )
            else:
                assert inputs.dtype == component_output.dtype
                assert inputs.device == component_output.device

            component_output_dim = component_output.shape[2]
            inputs[:, :, cursor : cursor + component_output_dim].copy_(component_output)
            cursor += component_output_dim
            del component_output
        assert cursor == input_dim

        if self.weights is None:
            self.weights = self.create_weights(input_dim)
        else:
            self.check_weights(input_dim)
        return inputs

    @abstractmethod
    def create_weights(self, input_dim: int) -> nn.Parameter:
        """
        Creates the probe weights.

        input_dim: the combined width of the tensors returned by the probe components.
        """

    @abstractmethod
    def check_weights(self, input_dim: int) -> None:
        """
        Checks that pre-existing probe weights match the dimensions of newly generated inputs.

        input_dim: the combined width of the tensors returned by the probe components.
        """

    @abstractmethod
    def forward(self, inputs: Tensor) -> torch.Tensor:
        """
        inputs: a tensor of shape [num_heads, total_num_index_tuples, vector_size]

        returns a tensor of shape [num_heads, total_num_index_tuples] where the values
        are logits expressing how well each index tuple corresponds to the feature being
        searched.
        """
