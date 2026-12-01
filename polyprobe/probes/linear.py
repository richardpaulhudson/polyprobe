# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import cast

import torch
from torch import Tensor, nn

from .probe import Probe

logger = logging.getLogger(__name__)


class LinearProbe(Probe):
    """
    A probe that performs logistic regression (no hidden layers).
    """

    def create_weights(self, input_dim: int) -> nn.Parameter:
        return nn.Parameter(
            torch.zeros(
                (self.num_heads, input_dim + 1),
                dtype=torch.float32,
                device=self.device,
            )
        )

    def check_weights(self, input_dim: int) -> None:
        weights = cast(nn.Parameter, self.weights)
        expected_width = input_dim + 1
        if weights.shape != (self.num_heads, expected_width):
            raise ValueError(
                f"Linear probe weights have shape {tuple(weights.shape)}, "
                f"expected {(self.num_heads, expected_width)}."
            )

    def forward(self, inputs: Tensor) -> torch.Tensor:
        return torch.einsum(
            "hv,hpv -> hp", self.weights[:, :-1], inputs.float()  # type: ignore[index]
        ) + self.weights[
            :, -1
        ].unsqueeze(  # type: ignore[index]
            1
        )
