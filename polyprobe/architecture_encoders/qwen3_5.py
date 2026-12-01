# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
from torch import Tensor, tensor
from transformer_lens import ActivationCache
from transformer_lens.utilities.components_utils import get_act_name

from polyprobe.activations import ActivationType

from .gqa import GQAAttentionArchitectureEncoder

logger = logging.getLogger(__name__)


class Qwen3_5ArchitectureEncoder(GQAAttentionArchitectureEncoder):
    """The Qwen3.5 architecture combines Gated DeltaNet linear attention
    with standard gated softmax attention in a 3:1 ratio, meaning that
    only every fourth layer is accessible to analysis by Polyprobe.
    """

    def stack_heads(
        self, cache: ActivationCache, activation_type: str, stop_at_layer: int
    ) -> torch.Tensor:
        all_tensors: list[Tensor] = []
        for layer in range(stop_at_layer):
            act_name = f"blocks.{layer}.attn.hook_{activation_type}"
            if act_name in cache:
                this_layer_tensors = cache[act_name]
                if activation_type == "q":
                    this_layer_tensors, _ = self._preprocess_gated_q_proj(
                        this_layer_tensors
                    )
                all_tensors.append(this_layer_tensors)
        if len(all_tensors) == 0:
            raise ValueError(
                f"No activations of type {activation_type} were recovered."
            )
        activation = (
            torch.cat(all_tensors, dim=0).permute(0, 2, 1, 3).flatten(0, 1).float()
        )
        if activation_type in ("k", "rot_k", "v"):
            activation = activation.repeat_interleave(self.queries_per_kv_head, dim=0)
        return activation

    def stack_attention_matrix(
        self,
        cache: ActivationCache,
        activation_type: ActivationType,
        stop_at_layer: int,
    ) -> torch.Tensor:
        all_tensors: list[Tensor] = []
        for layer in range(stop_at_layer):
            act_name = f"blocks.{layer}.attn.hook_{activation_type}"
            if act_name in cache:
                this_layer_tensors = cache[act_name]
                all_tensors.append(this_layer_tensors)
        if len(all_tensors) == 0:
            raise ValueError(
                f"No activations of type {activation_type} were recovered."
            )
        return torch.cat(all_tensors, dim=0).flatten(0, 1).flatten(1, 2).float()

    def _preprocess_gated_q_proj(self, gated: Tensor) -> tuple[Tensor, Tensor]:

        if gated.ndim == 4:  # from TL 4
            if gated.shape[2:] != (
                self.n_heads * 2,
                self.d_head,
            ):
                raise ValueError(f"Unexpected gated Q shape: {gated.shape}")
            gated = gated.flatten(start_dim=2)

        else:
            if gated.ndim != 3 or gated.shape[-1] != self.n_heads * self.d_head * 2:
                raise ValueError(f"Unexpected gated Q shape: {gated.shape}")

        gated = gated.reshape(*gated.shape[:2], self.n_heads, self.d_head * 2)
        return gated[..., : self.d_head], gated[..., self.d_head :]

    def get_head_infos(self) -> list[tuple[int, int]]:
        wanted_hook_names = [
            get_act_name("k", layer) for layer in range(self.bridge.cfg.n_layers)
        ]
        _, cache = self.bridge.run_with_cache(
            tensor([[5834]]).to(self.bridge.device),  # hardcoded 'hi'
            stop_at_layer=self.bridge.cfg.n_layers,
            return_type=None,
            names_filter=wanted_hook_names,
        )
        head_infos: list[tuple[int, int]] = []
        for layer in range(self.bridge.cfg.n_layers):
            if f"blocks.{layer}.attn.hook_k" in cache:
                head_infos.extend(
                    [(layer, head_num) for head_num in range(self.n_heads)]
                )
        return head_infos
