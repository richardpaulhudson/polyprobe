# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import ABC

import torch
from torch import Tensor

from polyprobe.activations import ActivationStore, ActivationType

from .probe_component import ProbeComponent

logger = logging.getLogger(__name__)


class IndexPairProbeComponent(ProbeComponent, ABC):
    """
    Index-pair probe components are probe components with arity 2.
    """

    @classmethod
    def check_arity(cls, arity: int) -> None:
        if arity != 2:
            raise ValueError(f"{cls.__name__} expects index tuples with arity 2.")

    @classmethod
    def check_rope_supported(cls, lm_architecture: str | None) -> None:
        """Implementations that depend on RoPE should call this method to check the
        architecture uses it.
        """
        super().check_lm_architecture(lm_architecture)
        if lm_architecture not in (
            "Qwen3ForCausalLM",
            "Qwen3_5ForCausalLM",
            "Cohere2ForCausalLM",
        ):
            raise ValueError(
                f"{cls.__name__} does not support {lm_architecture}. "
                f"Please feel free to alter the code if {lm_architecture} "
                "is a newly added architecture that uses RoPE."
            )


class LeftKProbeComponent(IndexPairProbeComponent):
    """
    Returns the key vector of the lefthand token.
    """

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"k"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["k"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["k"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        keys_activation = activation_store.activations["k"]
        relevant_keys = keys_activation[heads]

        lefthand_positions = self.get_positions(
            activation_store, index_tuples_list, 0, keys_activation.device
        )
        return relevant_keys[:, lefthand_positions, :]


class RightQProbeComponent(IndexPairProbeComponent):
    """
    Returns the query vector of the righthand token.
    """

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"q"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["q"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["q"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        queries_activation = activation_store.activations["q"]
        relevant_queries = queries_activation[heads]

        righthand_positions = self.get_positions(
            activation_store, index_tuples_list, 1, queries_activation.device
        )
        return relevant_queries[:, righthand_positions, :]


class LeftVProbeComponent(IndexPairProbeComponent):
    """
    Returns the value vector of the lefthand token.
    """

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"v"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["v"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["v"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        values_activation = activation_store.activations["v"]
        relevant_values = values_activation[heads]

        lefthand_positions = self.get_positions(
            activation_store, index_tuples_list, 0, values_activation.device
        )
        return relevant_values[:, lefthand_positions, :]


class RightVProbeComponent(IndexPairProbeComponent):
    """
    Returns the value vector of the righthand token.
    """

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"v"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["v"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["v"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        values_activation = activation_store.activations["v"]
        relevant_values = values_activation[heads]

        righthand_positions = self.get_positions(
            activation_store, index_tuples_list, 1, values_activation.device
        )
        return relevant_values[:, righthand_positions, :]


class LeftRotKProbeComponent(IndexPairProbeComponent):
    """
    Returns the rotated key vector of the lefthand token.
    """

    @classmethod
    def check_lm_architecture(cls, lm_architecture: str | None) -> None:
        super().check_lm_architecture(lm_architecture)
        cls.check_rope_supported(lm_architecture)

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"rot_k"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["rot_k"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["rot_k"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        rot_keys_activation = activation_store.activations["rot_k"]
        relevant_rot_keys = rot_keys_activation[heads]

        lefthand_positions = self.get_positions(
            activation_store, index_tuples_list, 0, rot_keys_activation.device
        )
        return relevant_rot_keys[:, lefthand_positions, :]


class RightRotQProbeComponent(IndexPairProbeComponent):
    """
    Returns the rotated query vector of the righthand token.
    """

    @classmethod
    def check_lm_architecture(cls, lm_architecture: str | None) -> None:
        super().check_lm_architecture(lm_architecture)
        cls.check_rope_supported(lm_architecture)

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"rot_q"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["rot_q"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["rot_q"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        rot_queries_activation = activation_store.activations["rot_q"]
        relevant_rot_queries = rot_queries_activation[heads]

        righthand_positions = self.get_positions(
            activation_store, index_tuples_list, 1, rot_queries_activation.device
        )
        return relevant_rot_queries[:, righthand_positions, :]


class QxKProbeComponent(IndexPairProbeComponent):
    """
    Returns the Hadamard product of the query vector of the righthand token
    and the key vector of the lefthand token.
    """

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"q", "k"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["q"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["q"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        keys_activation = activation_store.activations["k"]
        queries_activation = activation_store.activations["q"]

        relevant_keys = keys_activation[heads]
        relevant_queries = queries_activation[heads]

        lefthand_positions = self.get_positions(
            activation_store, index_tuples_list, 0, keys_activation.device
        )
        righthand_positions = self.get_positions(
            activation_store, index_tuples_list, 1, keys_activation.device
        )

        return (
            relevant_keys[:, lefthand_positions, :]
            * relevant_queries[:, righthand_positions, :]
        )


class RotQxRotKProbeComponent(IndexPairProbeComponent):
    """
    Returns the Hadamard product of the rotated query vector of the righthand
    token and the rotated key vector of the lefthand token.
    """

    @classmethod
    def check_lm_architecture(cls, lm_architecture: str | None) -> None:
        super().check_lm_architecture(lm_architecture)
        cls.check_rope_supported(lm_architecture)

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"rot_q", "rot_k"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["rot_q"].shape[2]

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["rot_q"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:
        rot_keys_activation = activation_store.activations["rot_k"]
        rot_queries_activation = activation_store.activations["rot_q"]

        relevant_rot_keys = rot_keys_activation[heads]
        relevant_rot_queries = rot_queries_activation[heads]

        lefthand_positions = self.get_positions(
            activation_store, index_tuples_list, 0, rot_keys_activation.device
        )
        righthand_positions = self.get_positions(
            activation_store, index_tuples_list, 1, rot_keys_activation.device
        )

        return (
            relevant_rot_keys[:, lefthand_positions, :]
            * relevant_rot_queries[:, righthand_positions, :]
        )


class AttnScoresProbeComponent(IndexPairProbeComponent):
    """
    Returns the attention score with which the righthand token attends to the lefthand token.
    """

    @classmethod
    def get_required_activation_types(cls) -> set[ActivationType]:
        return {"attn_scores"}

    def get_output_dimension(self, activation_store: ActivationStore) -> int:
        return 1

    def get_element_size(self, activation_store: ActivationStore) -> int:
        return activation_store.activations["attn_scores"].element_size()

    def build_output(
        self,
        activation_store: ActivationStore,
        index_tuples_list: list[Tensor],
        heads: list[int],
    ) -> Tensor:

        score_offset = 0
        attn_scores_list: list[Tensor] = []

        attn_score_activation = activation_store.activations["attn_scores"]
        for piece_idx, index_tuples in enumerate(index_tuples_list):
            num_tokens = (
                activation_store.piece_offsets[piece_idx + 1]
                - activation_store.piece_offsets[piece_idx]
            )
            flattened_size = num_tokens * num_tokens

            piece_scores = attn_score_activation[
                :,
                score_offset : score_offset + flattened_size,
            ].reshape(attn_score_activation.shape[0], num_tokens, num_tokens)

            left = index_tuples[:, 0].to(piece_scores.device, torch.long)
            right = index_tuples[:, 1].to(piece_scores.device, torch.long)

            attn_scores_list.append(piece_scores[heads][:, right, left])

            score_offset += flattened_size

        return torch.cat(attn_scores_list, dim=1).unsqueeze(-1)
