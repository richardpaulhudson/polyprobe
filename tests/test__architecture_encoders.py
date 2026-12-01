# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import Mock

import pytest
import torch
from common import MATRIX_TYPES, document_piece_list
from torch import Tensor
from transformer_lens import ActivationCache
from transformer_lens.model_bridge import TransformerBridge

from polyprobe.activations import ACTIVATION_TYPES, ActivationType
from polyprobe.architecture_encoders.gqa import GQAAttentionArchitectureEncoder
from polyprobe.architecture_encoders.opt import OPTArchitectureEncoder
from polyprobe.architecture_encoders.qwen3_5 import Qwen3_5ArchitectureEncoder
from polyprobe.manager import PolyprobeManager
from polyprobe.util import empty_cache

HEAD_TYPES: tuple[ActivationType, ...] = ("q", "k", "v", "rot_q", "rot_k", "z")
KV_TYPES: tuple[ActivationType, ...] = ("k", "v", "rot_k")

# The double underscore places this module before test_activations.py.
# These tests load several large models and must run before the shared
# session-scoped Qwen manager occupies GPU memory.


@pytest.mark.model
@pytest.mark.parametrize(
    "lm_name, num_layers, num_activation_layers, heads_per_layer, d_head, piece_offsets, num_tokens",
    [
        ("Qwen/Qwen3-4B", 7, 7, 32, 128, [0, 6, 12], 12),
        ("Qwen/Qwen3-4B", None, 36, 32, 128, [0, 6, 12], 12),
        ("Qwen/Qwen3.5-4B", 7, 1, 16, 256, [0, 6, 12], 12),
        ("Qwen/Qwen3.5-4B", None, 8, 16, 256, [0, 6, 12], 12),
        ("facebook/opt-125m", 5, 5, 12, 64, [0, 7, 14], 14),
        ("facebook/opt-125m", None, 12, 12, 64, [0, 7, 14], 14),
        ("CohereLabs/tiny-aya-base", 7, 7, 16, 128, [0, 8, 16], 16),
        ("CohereLabs/tiny-aya-base", None, 36, 16, 128, [0, 8, 16], 16),
    ],
)
def test_activation_store(
    lm_name: str,
    num_layers: int | None,
    num_activation_layers: int,
    heads_per_layer: int,
    d_head: int,
    piece_offsets: list[int],
    num_tokens: int,
) -> None:
    manager = PolyprobeManager(lm_name)
    test_document = document_piece_list(
        "The dog chased the cat. And it chased another cat.", manager.lm_encoder
    )
    pieces = test_document.pieces
    activation_types: set[ActivationType] = {
        at
        for at in ACTIVATION_TYPES
        if manager.lm_encoder.architecture_encoder.is_activation_type_supported(at)
    }
    activation_store = manager.lm_encoder.encode(
        pieces, activation_types, num_layers, None
    )

    activations = activation_store.activations
    assert activation_store.piece_offsets == piece_offsets

    offsets = activation_store.piece_offsets
    piece_lengths = [end - start for start, end in zip(offsets, offsets[1:])]

    # Offsets must describe all concatenated tokens.
    assert offsets[0] == 0
    assert offsets[-1] == activations["q"].shape[1]

    assert activations["k"].shape == (
        num_activation_layers * heads_per_layer,
        num_tokens,
        d_head,
    )
    assert activations["q"].shape == (
        num_activation_layers * heads_per_layer,
        num_tokens,
        d_head,
    )
    assert activations["v"].shape == (
        num_activation_layers * heads_per_layer,
        num_tokens,
        d_head,
    )
    assert activations["z"].shape == (
        num_activation_layers * heads_per_layer,
        num_tokens,
        d_head,
    )
    if manager.lm_encoder.architecture_encoder.is_activation_type_supported("rot_k"):
        assert activations["rot_k"].shape == (
            num_activation_layers * heads_per_layer,
            num_tokens,
            d_head,
        )
        assert activations["rot_q"].shape == (
            num_activation_layers * heads_per_layer,
            num_tokens,
            d_head,
        )

    num_attn_scores = sum(n**2 for n in piece_lengths)

    assert activations["attn_scores"].shape == (
        num_activation_layers * heads_per_layer,
        num_attn_scores,
    )
    assert activations["pattern"].shape == (
        num_activation_layers * heads_per_layer,
        num_attn_scores,
    )

    # check that the attention logits and softmaxes only have values in the causal direction
    first_piece_attention_logits = activations["attn_scores"][
        :, : activation_store.piece_offsets[1] ** 2
    ].reshape(-1, activation_store.piece_offsets[1], activation_store.piece_offsets[1])
    first_piece_attention_softmax = activations["pattern"][
        :, : activation_store.piece_offsets[1] ** 2
    ].reshape(-1, activation_store.piece_offsets[1], activation_store.piece_offsets[1])
    mask = (
        torch.arange(first_piece_attention_logits.shape[1])[:, None]
        < torch.arange(first_piece_attention_logits.shape[2])[None, :]
    )
    assert torch.all(
        first_piece_attention_logits[..., mask] <= -65000
    ) or torch.allclose(
        first_piece_attention_logits[..., mask],
        torch.zeros_like(first_piece_attention_softmax[..., mask]),
        atol=0.0,
    )

    assert torch.allclose(
        first_piece_attention_softmax[..., mask],
        torch.zeros_like(first_piece_attention_softmax[..., mask]),
        atol=0.0,
    )
    empty_cache(manager.device)


@pytest.mark.model
@pytest.mark.parametrize(
    "claimed_activation_type",
    ["rot_k", "not_exists"],
)
def test_activation_type_not_supported(claimed_activation_type: str) -> None:
    manager = PolyprobeManager("facebook/opt-125m")
    test_document = document_piece_list(
        "The dog chased the cat. And it chased another cat.", manager.lm_encoder
    )
    pieces = test_document.pieces
    with pytest.raises(ValueError):
        # Deliberately exercise runtime rejection of an invalid activation name.
        manager.lm_encoder.encode(
            pieces, {cast(ActivationType, claimed_activation_type)}, 7, None
        )


def _bridge(
    n_heads: int = 4,
    n_kv_heads: int | None = 2,
    n_layers: int = 2,
    d_head: int = 3,
) -> TransformerBridge:
    # This minimal test double supplies the bridge attributes under test.
    return cast(
        TransformerBridge,
        SimpleNamespace(
            cfg=SimpleNamespace(
                n_heads=n_heads,
                n_key_value_heads=n_kv_heads,
                n_layers=n_layers,
                d_head=d_head,
            ),
            device=torch.device("cpu"),
        ),
    )


def _cache(activations: dict[str, Tensor]) -> ActivationCache:
    # Stacking only needs mapping access. Keep the test-double cast here so
    # encoder calls still use their declared ActivationCache interface.
    return cast(ActivationCache, activations)


def _head_tensor(
    layer: int,
    n_heads: int,
    n_tokens: int = 3,
    d_head: int = 3,
) -> Tensor:
    """Distinct values expose swaps of layers, heads, tokens, or dimensions."""
    result = torch.empty((1, n_tokens, n_heads, d_head), dtype=torch.float64)
    for token in range(n_tokens):
        for head in range(n_heads):
            for dim in range(d_head):
                result[0, token, head, dim] = (
                    1000 * layer + 100 * head + 10 * token + dim
                )
    return result


def _matrix_tensor(layer: int, n_heads: int = 4, n_tokens: int = 3) -> Tensor:
    result = torch.empty((1, n_heads, n_tokens, n_tokens), dtype=torch.float64)
    for head in range(n_heads):
        for query in range(n_tokens):
            for key in range(n_tokens):
                result[0, head, query, key] = (
                    1000 * layer + 100 * head + 10 * query + key
                )
    return result


def _expected_heads(
    layers: Sequence[int],
    n_heads: int = 4,
    repeat: int = 1,
    n_tokens: int = 3,
    d_head: int = 3,
) -> Tensor:
    # Deliberately use explicit indexing rather than the implementation's
    # cat/permute/flatten chain, to provide an independent ordering oracle.
    return torch.tensor(
        [
            [
                [
                    1000 * layer + 100 * (head // repeat) + 10 * token + dim
                    for dim in range(d_head)
                ]
                for token in range(n_tokens)
            ]
            for layer in layers
            for head in range(n_heads)
        ],
        dtype=torch.float32,
    )


def _expected_matrices(
    layers: Sequence[int],
    n_heads: int = 4,
    n_tokens: int = 3,
) -> Tensor:
    return torch.tensor(
        [
            [
                1000 * layer + 100 * head + 10 * query + key
                for query in range(n_tokens)
                for key in range(n_tokens)
            ]
            for layer in layers
            for head in range(n_heads)
        ],
        dtype=torch.float32,
    )


@pytest.mark.parametrize("activation_type", HEAD_TYPES)
@pytest.mark.parametrize("n_kv_heads", [None, 4, 2, 1])
def test_gqa_exact_head_order_and_kv_expansion(
    activation_type: ActivationType,
    n_kv_heads: int | None,
) -> None:
    encoder = GQAAttentionArchitectureEncoder(_bridge(n_kv_heads=n_kv_heads))
    repeat = 4 // (n_kv_heads or 4) if activation_type in KV_TYPES else 1
    cache: dict[str, Tensor] = {
        f"blocks.{layer}.attn.hook_{activation_type}": _head_tensor(layer, 4 // repeat)
        for layer in range(3)
    }
    actual = encoder.stack_heads(_cache(cache), activation_type, stop_at_layer=2)
    torch.testing.assert_close(
        actual, _expected_heads([0, 1], repeat=repeat), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "encoder_class", [GQAAttentionArchitectureEncoder, OPTArchitectureEncoder]
)
@pytest.mark.parametrize("activation_type", MATRIX_TYPES)
def test_attention_flattening_preserves_query_key_order(
    encoder_class: type[GQAAttentionArchitectureEncoder] | type[OPTArchitectureEncoder],
    activation_type: ActivationType,
) -> None:
    encoder = encoder_class(_bridge())
    cache: dict[str, Tensor] = {
        f"blocks.{layer}.attn.hook_{activation_type}": _matrix_tensor(layer)
        for layer in range(3)
    }
    actual = encoder.stack_attention_matrix(
        _cache(cache), activation_type, stop_at_layer=2
    )
    torch.testing.assert_close(actual, _expected_matrices([0, 1]), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["3d", "4d"])
def test_qwen_gated_query_split_preserves_each_heads_query_and_gate(
    layout: Literal["3d", "4d"],
) -> None:
    encoder = Qwen3_5ArchitectureEncoder(_bridge())
    query = _head_tensor(1, 4)
    gate = _head_tensor(7, 4)
    # The projection interleaves query and gate per head, not globally.
    projection = torch.cat([query, gate], dim=-1)
    if layout == "3d":
        projection = projection.reshape(1, 3, 24)
    else:
        projection = projection.reshape(1, 3, 8, 3)
    actual_query, actual_gate = encoder._preprocess_gated_q_proj(projection)
    torch.testing.assert_close(actual_query, query, rtol=0, atol=0)
    torch.testing.assert_close(actual_gate, gate, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape",
    [(), (24,), (3, 24), (1, 3, 23), (1, 3, 4, 6), (1, 3, 8, 2), (1, 1, 3, 8, 3)],
)
def test_qwen_gated_query_rejects_invalid_shapes(shape: tuple[int, ...]) -> None:
    encoder = Qwen3_5ArchitectureEncoder(_bridge())
    with pytest.raises(ValueError, match="Unexpected gated Q shape"):
        encoder._preprocess_gated_q_proj(torch.zeros(shape))


@pytest.mark.parametrize("activation_type", HEAD_TYPES + MATRIX_TYPES)
@pytest.mark.parametrize(
    "stop_at_layer, expected_layers", [(3, []), (4, [3]), (7, [3]), (8, [3, 7])]
)
def test_qwen_sparse_attention_layers_and_exclusive_stop(
    activation_type: ActivationType,
    stop_at_layer: int,
    expected_layers: Sequence[int],
) -> None:
    encoder = Qwen3_5ArchitectureEncoder(_bridge(n_layers=8))
    cache: dict[str, Tensor] = {}
    repeat = 2 if activation_type in KV_TYPES else 1
    for layer in (3, 7):
        if activation_type in MATRIX_TYPES:
            value = _matrix_tensor(layer)
        else:
            value = _head_tensor(layer, 4 // repeat)
            if activation_type == "q":
                value = torch.cat([value, value + 5000], dim=-1).reshape(1, 3, 24)
        cache[f"blocks.{layer}.attn.hook_{activation_type}"] = value
    method = (
        encoder.stack_attention_matrix
        if activation_type in MATRIX_TYPES
        else encoder.stack_heads
    )
    if not expected_layers:
        with pytest.raises(ValueError, match="No activations of type"):
            method(_cache(cache), activation_type, stop_at_layer)
        return
    actual = method(_cache(cache), activation_type, stop_at_layer)
    expected = (
        _expected_matrices(expected_layers)
        if activation_type in MATRIX_TYPES
        else _expected_heads(expected_layers, repeat=repeat)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "encoder_class", [GQAAttentionArchitectureEncoder, OPTArchitectureEncoder]
)
def test_dense_head_metadata_is_layer_major(
    encoder_class: type[GQAAttentionArchitectureEncoder] | type[OPTArchitectureEncoder],
) -> None:
    encoder = encoder_class(_bridge())
    assert encoder.get_head_infos() == [
        (layer, head) for layer in range(2) for head in range(4)
    ]


def test_qwen_head_metadata_retains_original_sparse_layer_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge(n_layers=8)
    run_with_cache = Mock(
        return_value=(
            None,
            _cache(
                {
                    f"blocks.{layer}.attn.hook_k": _head_tensor(layer, 2)
                    for layer in (3, 7)
                }
            ),
        )
    )
    monkeypatch.setattr(bridge, "run_with_cache", run_with_cache, raising=False)
    encoder = Qwen3_5ArchitectureEncoder(bridge)
    assert encoder.get_head_infos() == [
        (layer, head) for layer in (3, 7) for head in range(4)
    ]
    run_with_cache.assert_called_once()
    call_args = run_with_cache.call_args
    assert call_args is not None
    assert call_args.kwargs["stop_at_layer"] == 8
    assert call_args.kwargs["return_type"] is None


@pytest.mark.parametrize("activation_type", ACTIVATION_TYPES)
def test_architecture_support_contract(activation_type: ActivationType) -> None:
    assert GQAAttentionArchitectureEncoder.is_activation_type_supported(activation_type)
    assert Qwen3_5ArchitectureEncoder.is_activation_type_supported(activation_type)
    assert OPTArchitectureEncoder.is_activation_type_supported(activation_type) == (
        activation_type not in ("rot_k", "rot_q")
    )
