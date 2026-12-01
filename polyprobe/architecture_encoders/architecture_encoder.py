# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import ABC, abstractmethod

import torch
from transformer_lens import ActivationCache
from transformer_lens.model_bridge import TransformerBridge

from polyprobe.activations import ActivationType

logger = logging.getLogger(__name__)


class ArchitectureEncoder(ABC):
    """
    Instances are responsible for LM encoding.
    Each instance maps to one or more architectures under
    https://github.com/TransformerLensOrg/TransformerLens/tree/main/transformer_lens/model_bridge/supported_architectures.
    """

    def __init__(
        self,
        bridge: TransformerBridge,
    ):
        self.bridge = bridge
        self.n_heads = self.bridge.cfg.n_heads
        self.d_head = self.bridge.cfg.d_head

    @classmethod
    def is_activation_type_supported(cls, actiivation_type: ActivationType) -> bool:
        """
        An implementation should subclass this method and return *False* for activation types
        that it does not support.
        """
        return True

    @abstractmethod
    def stack_heads(
        self,
        cache: ActivationCache,
        activation_type: ActivationType,
        stop_at_layer: int,
    ) -> torch.Tensor:
        """
        Returns a tensor of shape (heads, tokens, dim) containing the activations of the specified type for a document piece.

        activation_type: one of 'k', 'q', 'v', 'rot_k', 'rot_q', or 'z' specifying the activations to stack.
        """

    @abstractmethod
    def stack_attention_matrix(
        self,
        cache: ActivationCache,
        activation_type: ActivationType,
        stop_at_layer: int,
    ) -> torch.Tensor:
        """Returns a tensor of shape (heads, attending tokens * attended tokens) containing the activations of the specified type for a document piece.

        activation_type: one of 'attn_scores', 'pattern' specifying the activations to stack.
        """

    @abstractmethod
    def get_head_infos(self) -> list[tuple[int, int]]:
        """Returns a list of tuples of the form (<layer num>, <head num>) describing
        the attention heads encoded by the LM. Note that in some architectures not all layers
        are attention layers, in which case the assigned layer numbers are not
        contiguous.
        """
