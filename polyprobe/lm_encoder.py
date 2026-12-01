# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
import warnings
from typing import Any, cast

import torch
import transformers
from torch import Tensor
from tqdm.auto import tqdm as Tqdm
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities.components_utils import get_act_name
from transformers import AutoTokenizer

from polyprobe.activations import ACTIVATION_TYPES, ActivationStore, ActivationType
from polyprobe.document import DocumentPiece
from polyprobe.registry import PolyprobeRegistry

logger = logging.getLogger(__name__)
ARCHITECTURES_TO_ARCHITECTURE_ENCODER_NAMES = {
    "OPTForCausalLM": "OPTArchitectureEncoder",
    "Qwen3ForCausalLM": "GQAAttentionArchitectureEncoder",
    "Qwen3_5ForCausalLM": "Qwen3_5ArchitectureEncoder",
    # note that for Cohere2, rot_q and rot_k are normalized but not in fact rotated in NoPE layers.
    "Cohere2ForCausalLM": "GQAAttentionArchitectureEncoder",
}


class LMEncoder:
    """Encodes documents with a transformer language model and adds the observed vectors
    to their representations.

    Chooses the most appropriate floating-point data type based on the hardware architecture.

    lm_name: the Hugging Face name of the LM, e.g. "Qwen/Qwen3-4B".
    """

    def __init__(
        self,
        registry: PolyprobeRegistry,
        lm_name: str,
        device: torch.device,
        architectures_to_architecture_encoder_names: dict[str, str] | None,
    ):
        self.registry = registry
        self.lm_name = lm_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            lm_name, use_fast=True, trust_remote_code=False
        )
        if not self.tokenizer.is_fast:
            raise ValueError("Need a fast tokenizer for offset mapping alignment.")
        if device.type == "cuda" and torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            dtype = torch.bfloat16
        elif device.type == "cpu":
            dtype = torch.float32
        else:
            dtype = torch.float16

        model_type = transformers.AutoConfig.from_pretrained(
            lm_name,
            trust_remote_code=False,
        ).model_type
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Hook alias .* did not resolve.*",
                category=UserWarning,
                module=r"transformer_lens",
            )
            if model_type in {"qwen3_5", "qwen3_5_text"}:
                # necessary to stop the vision model from being loaded
                text_config = transformers.Qwen3_5TextConfig.from_pretrained(lm_name)
                hf_model = transformers.Qwen3_5ForCausalLM.from_pretrained(
                    lm_name,
                    config=text_config,
                    torch_dtype=dtype,
                    attn_implementation="eager",
                )
                cast(torch.nn.Module, hf_model).to(device=device, dtype=dtype)
                self.bridge = TransformerBridge.boot_transformers(
                    lm_name,
                    hf_model=hf_model,
                    device=device,
                    dtype=dtype,
                    trust_remote_code=False,
                )
            else:
                self.bridge = TransformerBridge.boot_transformers(
                    lm_name,
                    device=device,
                    dtype=dtype,
                    trust_remote_code=False,
                )
            self.bridge.eval()
        self.architecture = self.bridge.cfg.architecture
        if architectures_to_architecture_encoder_names is None:
            architectures_to_architecture_encoder_names = (
                ARCHITECTURES_TO_ARCHITECTURE_ENCODER_NAMES
            )
        if self.architecture not in architectures_to_architecture_encoder_names:
            raise ValueError(f"LM Architecture {self.architecture} is not supported.")
        architecture_encoder_type = registry.get_architecture_encoder_type(
            architectures_to_architecture_encoder_names[self.architecture]
        )
        self.architecture_encoder = architecture_encoder_type(self.bridge)
        self.heads_per_layer = self.bridge.cfg.n_heads
        self.head_infos = self.architecture_encoder.get_head_infos()
        self.parameters: dict[str, Any] = {}

    def create_document_piece(self, text: str, identifier: str) -> DocumentPiece:
        tokenized = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
        )
        input_ids = tokenized["input_ids"]
        lm_offsets = [
            (lo[0], lo[1]) for lo in tokenized["offset_mapping"].squeeze(0).tolist()
        ]

        return DocumentPiece(
            text=text,
            input_ids=input_ids,
            lm_offsets=lm_offsets,
            identifier=identifier,
        )

    def encode(
        self,
        pieces: list[DocumentPiece],
        activation_types: set[ActivationType],
        stop_at_layer: int | None,
        progress: Tqdm | None,  # type: ignore[type-arg]
    ) -> ActivationStore:
        """
        Encodes the document pieces with the LM and gathers and returns
        the required activation generated within all heads up to the specified layer.

        pieces: the document pieces to encode.
        activation_types: the activation types required by the probe.
        stop_at_layer: the number of layers to encode.
        progress_bar: an existing progress bar, or *None* if none is being displayed.
        """
        if not pieces:
            raise ValueError("Cannot encode an empty list of document pieces.")
        for activation_type in activation_types:
            if activation_type not in ACTIVATION_TYPES:
                raise ValueError(
                    f"Activation type {activation_type} is not supported by Polyprobe."
                )
            if not self.architecture_encoder.is_activation_type_supported(
                activation_type
            ):
                raise ValueError(
                    f"Activation type {activation_type} is not supported by architecture encoder {type(self.architecture_encoder).__name__}."
                )
        if stop_at_layer is None:
            stop_at_layer = self.head_infos[-1][0] + 1

        wanted_hook_names = [
            get_act_name(act, layer)
            for layer in range(stop_at_layer)
            for act in activation_types
        ]

        activation_types_to_activation_lists: dict[ActivationType, list[Tensor]] = {
            activation_type: [] for activation_type in activation_types
        }
        piece_offsets: list[int] = [0]
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Hook alias .* did not resolve.*",
                category=UserWarning,
                module=r"transformer_lens",
            )
            for piece in pieces:
                _, cache = self.bridge.run_with_cache(
                    piece.input_ids.to(self.device),
                    stop_at_layer=stop_at_layer,
                    return_type=None,
                    names_filter=wanted_hook_names,
                )
                piece_offsets.append(piece_offsets[-1] + len(piece.input_ids[0]))
                for activation_type in activation_types:
                    if activation_type in ("attn_scores", "pattern"):
                        activation = self.architecture_encoder.stack_attention_matrix(
                            cache,
                            activation_type,
                            stop_at_layer,
                        )
                    else:
                        activation = self.architecture_encoder.stack_heads(
                            cache,
                            activation_type,
                            stop_at_layer,
                        )
                    activation = activation.to(torch.device("cpu"), dtype=torch.float32)
                    activation_types_to_activation_lists[activation_type].append(
                        activation
                    )
                if progress is not None:
                    progress.update(1)

            return ActivationStore(
                activations={
                    activation_type: torch.cat(activation_list, dim=1)
                    for activation_type, activation_list in activation_types_to_activation_lists.items()
                },
                piece_offsets=piece_offsets,
            )
