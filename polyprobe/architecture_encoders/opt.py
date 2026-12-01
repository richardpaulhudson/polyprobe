# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from transformer_lens import ActivationCache

from polyprobe.activations import ActivationType

from .architecture_encoder import ArchitectureEncoder


class OPTArchitectureEncoder(ArchitectureEncoder):
    """For e.g. facebook/opt-125m. This is a good test for a model whose tokenizer adds a BOS token
    at the beginning of the stream as well as for one that does not use RoPE."""

    @classmethod
    def is_activation_type_supported(cls, activation_type: ActivationType) -> bool:
        return activation_type not in ("rot_q", "rot_k")

    def stack_heads(
        self, cache: ActivationCache, activation_type: str, stop_at_layer: int
    ) -> torch.Tensor:
        all_tensors: list[Tensor] = []
        for layer in range(stop_at_layer):
            this_layer_tensors = cache[f"blocks.{layer}.attn.hook_{activation_type}"]
            all_tensors.append(this_layer_tensors)
        if len(all_tensors) == 0:
            raise ValueError(
                f"No activations of type {activation_type} were recovered."
            )
        return torch.cat(all_tensors, dim=0).permute(0, 2, 1, 3).flatten(0, 1).float()

    def stack_attention_matrix(
        self,
        cache: ActivationCache,
        activation_type: ActivationType,
        stop_at_layer: int,
    ) -> torch.Tensor:
        all_tensors: list[Tensor] = []
        for layer in range(stop_at_layer):
            this_layer_tensors = cache[f"blocks.{layer}.attn.hook_{activation_type}"]
            all_tensors.append(this_layer_tensors)
        return torch.cat(all_tensors, dim=0).flatten(0, 1).flatten(1, 2).float()

    def get_head_infos(self) -> list[tuple[int, int]]:
        head_infos: list[tuple[int, int]] = []
        for layer in range(self.bridge.cfg.n_layers):
            head_infos.extend([(layer, head_num) for head_num in range(self.n_heads)])
        return head_infos
