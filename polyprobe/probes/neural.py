# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
import math
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from polyprobe.probe_components.probe_component import ProbeComponent

logger = logging.getLogger(__name__)
from .probe import Probe


class DenseFeedForwardProbe(Probe):
    """
    A probe with a configurable number of hidden layers and hidden-layer width.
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
        hidden_layer_shape: tuple[int, int],
    ):
        """
        probe_components: the list of probe components providing the input to probe.
        heads:  either a list of head indices, or a (start, end) range of head indices which is
            converted to a list of head indices before being copied to *self*.
        head_infos: a list of (<layer no>, <head no>) tuples describing the head at each head index.
        seed: required for reproducibility when weights are initialised within a neural probe during training.
        hidden_layer_shape: a (num_layers, width) tuple.
        """
        super().__init__(
            components, heads, head_infos, device, weights=weights, seed=seed
        )
        if type(hidden_layer_shape) != tuple:
            raise ValueError("hidden_layer_shape must contain positive integers.")
        if len(hidden_layer_shape) != 2:
            raise ValueError("hidden_layer_shape must be a (num_layers, width) tuple.")
        if (
            type(hidden_layer_shape[0]) != int
            or type(hidden_layer_shape[1]) != int
            or hidden_layer_shape[0] < 1
            or hidden_layer_shape[1] < 1
        ):
            raise ValueError("hidden_layer_shape must contain positive integers.")
        self.hidden_layer_shape = hidden_layer_shape

    def create_weights(self, input_dim: int) -> nn.Parameter:
        num_hidden_layers, hidden_layer_width = self.hidden_layer_shape

        if self.seed is None:
            raise ValueError(
                "A seed is required when initialising neural-probe weights."
            )

        torch_rng = torch.Generator(device=self.device)
        torch_rng.manual_seed(self.seed)

        weights_initial_layer = torch.empty(
            (self.num_heads, hidden_layer_width, input_dim + 1),
            dtype=torch.float32,
            device=self.device,
        )
        weights_intermediate_layers = [
            torch.empty(
                (self.num_heads, hidden_layer_width, hidden_layer_width + 1),
                dtype=torch.float32,
                device=self.device,
            )
            for _ in range(num_hidden_layers - 1)
        ]
        weights_final_layer = torch.empty(
            (self.num_heads, hidden_layer_width + 1),
            dtype=torch.float32,
            device=self.device,
        )
        # PyTorch does not define calculate_gain("gelu"), so we use gain 1.
        first_layer_bound = math.sqrt(6.0 / (input_dim + hidden_layer_width))
        intermediate_layer_bound = math.sqrt(6.0 / (hidden_layer_width * 2))
        final_layer_bound = math.sqrt(6.0 / (hidden_layer_width + 1))

        # Initial-layer weights
        weights_initial_layer[:, :, :-1].uniform_(
            -first_layer_bound,
            first_layer_bound,
            generator=torch_rng,
        )
        # Initial-layer biases
        weights_initial_layer[:, :, -1].zero_()

        for layer_weights in weights_intermediate_layers:
            # Intermediate-layer weights
            layer_weights[:, :, :-1].uniform_(
                -intermediate_layer_bound,
                intermediate_layer_bound,
                generator=torch_rng,
            )
            # Intermediate-layer biases.
            layer_weights[:, :, -1].zero_()

        # Final-layer weights.
        weights_final_layer[:, :-1].uniform_(
            -final_layer_bound,
            final_layer_bound,
            generator=torch_rng,
        )

        # Final-layer biases.
        weights_final_layer[:, -1].zero_()

        weights = [weights_initial_layer.flatten(start_dim=1)]
        weights.extend(
            [
                weights_intermediate_layer.flatten(start_dim=1)
                for weights_intermediate_layer in weights_intermediate_layers
            ]
        )
        weights.append(weights_final_layer)

        # Flatten all layers for each head into one parameter vector.
        return nn.Parameter(torch.cat(weights, dim=1))

    def check_weights(self, input_dim: int) -> None:
        weights = cast(nn.Parameter, self.weights)
        (
            initial,
            intermediate,
            final,
        ) = self._get_layer_widths(input_dim)

        expected_width = (
            initial + intermediate * (self.hidden_layer_shape[0] - 1) + final
        )
        if weights.shape != (self.num_heads, expected_width):
            raise ValueError(
                f"DenseFeedForwardProbe weights have shape {tuple(weights.shape)}, "
                f"expected {(self.num_heads, expected_width)}."
            )

    def forward(self, inputs: Tensor) -> torch.Tensor:
        weights = cast(nn.Parameter, self.weights)
        float_inputs = inputs.float()

        num_hidden_layers, hidden_layer_width = self.hidden_layer_shape
        input_dim = inputs.shape[2]
        (
            initial_layer_weights_width,
            intermediate_layer_weights_width,
            final_layer_width,
        ) = self._get_layer_widths(input_dim)

        weights_initial_layer = weights[:, :initial_layer_weights_width].reshape(
            self.num_heads,
            hidden_layer_width,
            input_dim + 1,
        )
        cursor = initial_layer_weights_width

        weights_intermediate_layers: list[Tensor] = []
        for _ in range(num_hidden_layers - 1):
            weights_intermediate_layers.append(
                weights[:, cursor : cursor + intermediate_layer_weights_width].reshape(
                    self.num_heads,
                    hidden_layer_width,
                    hidden_layer_width + 1,
                )
            )
            cursor += intermediate_layer_weights_width

        assert cursor + final_layer_width == weights.shape[1]
        final_layer_weights = weights[:, cursor:]

        hidden = torch.einsum(
            "hki,hpi->hpk",
            weights_initial_layer[:, :, :-1],
            float_inputs,
        )

        hidden = hidden + weights_initial_layer[:, :, -1].unsqueeze(1)
        hidden = F.gelu(hidden)

        for weights_intermediate_layer in weights_intermediate_layers:
            hidden = torch.einsum(
                "hki,hpi->hpk",
                weights_intermediate_layer[:, :, :-1],
                hidden,
            )
            hidden = hidden + weights_intermediate_layer[:, :, -1].unsqueeze(1)
            hidden = F.gelu(hidden)

        outputs = torch.einsum(
            "hk,hpk->hp",
            final_layer_weights[:, :-1],
            hidden,
        )
        outputs += final_layer_weights[:, -1].unsqueeze(1)

        return outputs

    def _get_layer_widths(self, input_dim: int) -> tuple[int, int, int]:
        _, hidden_layer_width = self.hidden_layer_shape
        initial_layer_weights_width = hidden_layer_width * (input_dim + 1)
        intermediate_layer_weights_width = hidden_layer_width * (hidden_layer_width + 1)
        final_layer_width = hidden_layer_width + 1
        return (
            initial_layer_weights_width,
            intermediate_layer_weights_width,
            final_layer_width,
        )
