# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from transformer_lens import ActivationCache
from transformer_lens.model_bridge import TransformerBridge

from polyprobe.activations import ActivationType

from .architecture_encoder import ArchitectureEncoder


class GQAAttentionArchitectureEncoder(ArchitectureEncoder):
    """Encoder for standard full attention and grouped-query attention (GQA) architectures.

    Assumes:
    - Attention hooks use TransformerLens's standard tensor layouts.
    - All transformer layers contain conventional attention.
    - K/V heads can be expanded to query heads using GQA.

    Note that this architecture encoder is used for the Cohere2 architecture, where
    rot_k and rot_q tensors are output at all heads but are only actually rotated
    as well as normalised on RoPE layers; there are also NoPE layers, where the tensors
    are normalised but not rotated.

    """

    @classmethod
    def is_activation_type_supported(cls, activation_type: ActivationType) -> bool:
        return True  # supports all attention types supported by Polyprobe

    def __init__(
        self,
        bridge: TransformerBridge,
    ):
        super().__init__(bridge)
        n_query_heads = bridge.cfg.n_heads
        n_kv_heads = bridge.cfg.n_key_value_heads or n_query_heads
        self.queries_per_kv_head = n_query_heads // n_kv_heads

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
        encoding = (
            torch.cat(all_tensors, dim=0).permute(0, 2, 1, 3).flatten(0, 1).float()
        )
        if activation_type in ("k", "rot_k", "v"):
            encoding = encoding.repeat_interleave(self.queries_per_kv_head, dim=0)
        return encoding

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
