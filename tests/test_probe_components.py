# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Literal, cast

import pytest
import torch

from polyprobe.activations import ActivationStore, ActivationType
from polyprobe.document import DocumentPieceList
from polyprobe.manager import PolyprobeManager
from polyprobe.registry import PolyprobeRegistry

Position = Literal["left", "right", "both"]


@pytest.mark.model
@pytest.mark.parametrize(
    "probe_component_name, heads, num_heads, test_activation_key, test_activation_shape, output_dim, position",
    [
        ("LeftKProbeComponent", [1], 1, "k", (224, 12, 128), 128, "left"),
        ("LeftKProbeComponent", [1, 4], 2, "k", (224, 12, 128), 128, "left"),
        ("RightQProbeComponent", [1], 1, "q", (224, 12, 128), 128, "right"),
        (
            "LeftRotKProbeComponent",
            [1, 4],
            2,
            "rot_k",
            (224, 12, 128),
            128,
            "left",
        ),
        ("RightRotQProbeComponent", [1], 1, "rot_q", (224, 12, 128), 128, "right"),
        ("LeftVProbeComponent", [1, 4], 2, "v", (224, 12, 128), 128, "left"),
        ("RightVProbeComponent", [1, 4], 2, "v", (224, 12, 128), 128, "right"),
        ("QxKProbeComponent", [1, 4], 2, "q", (224, 12, 128), 128, "both"),
        (
            "RotQxRotKProbeComponent",
            [1, 4],
            2,
            "rot_k",
            (224, 12, 128),
            128,
            "both",
        ),
        (
            "AttnScoresProbeComponent",
            [1, 4],
            2,
            "attn_scores",
            (224, 144),
            1,
            "both",
        ),
    ],
)
def test_probe_components(
    registry: PolyprobeRegistry,
    manager: PolyprobeManager,
    english_nonsense: DocumentPieceList,
    probe_component_name: str,
    heads: list[int],
    num_heads: int,
    test_activation_key: ActivationType,
    test_activation_shape: tuple[int, ...],
    output_dim: int,
    position: Position,
    device: torch.device,
) -> None:
    probe_component = registry.get_probe_component_type(probe_component_name)()
    with pytest.raises(ValueError):
        probe_component.check_arity(3)
    activation_types = probe_component.get_required_activation_types()
    piece = english_nonsense.pieces[0]
    index_tuple_selector = registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )()
    activation_store = manager.lm_encoder.encode([piece], activation_types, 7, None)
    assert set(activation_store.activations.keys()) == activation_types
    assert (
        activation_store.activations[test_activation_key].shape == test_activation_shape
    )
    assert activation_store.piece_offsets == [0, 12]
    assert probe_component.get_output_dimension(activation_store) == output_dim
    assert probe_component.get_element_size(activation_store) == 4
    index_tuples = index_tuple_selector.get_index_tuples(piece, 2)
    built_output = probe_component.build_output(
        activation_store, [index_tuples], heads
    ).to(device)
    assert index_tuples.ndim == 2 and index_tuples.shape[1] == 2
    assert built_output.shape == (num_heads, index_tuples.shape[0], output_dim)

    if position != "both":
        matchables = index_tuples[:, 0] if position == "left" else index_tuples[:, 1]
        for pair_idx in torch.unique(matchables):
            input_idx = torch.where(matchables == pair_idx)[0]
            group = built_output[:, input_idx, :output_dim]
            expected = group[:, :1, :]
            assert torch.equal(
                group, expected.expand_as(group)
            ), f"Mismatch for value {pair_idx.item()}"


@pytest.mark.parametrize(
    "probe_component_name, arity",
    [
        ("LeftKProbeComponent", 1),
        ("LeftKProbeComponent", 0),
        ("LeftKProbeComponent", -1),
        ("AttnScoresProbeComponent", 3),
    ],
)
def test_disallowed_arity(
    registry: PolyprobeRegistry, probe_component_name: str, arity: int
) -> None:

    probe_component = registry.get_probe_component_type(probe_component_name)()
    with pytest.raises(ValueError):
        probe_component.check_arity(arity)


@pytest.mark.parametrize(
    "probe_component_name, lm_architecture, error",
    [
        ("LeftKProbeComponent", "OPTForCausalLM", False),
        ("LeftKProbeComponent", "Qwen3_5ForCausalLM", False),
        ("LeftRotKProbeComponent", "Qwen3_5ForCausalLM", False),
        ("LeftRotKProbeComponent", "OPTForCausalLM", True),
        ("RightRotQProbeComponent", "OPTForCausalLM", True),
        ("RotQxRotKProbeComponent", "OPTForCausalLM", True),
    ],
)
def test_disallowed_lm_architecture(
    registry: PolyprobeRegistry,
    probe_component_name: str,
    lm_architecture: str,
    error: bool,
) -> None:

    probe_component = registry.get_probe_component_type(probe_component_name)()
    if error:
        with pytest.raises(ValueError):
            probe_component.check_lm_architecture(lm_architecture)
    else:
        probe_component.check_lm_architecture(lm_architecture)


def _activation_store(piece_scores: list[torch.Tensor]) -> ActivationStore:
    """Pack [head, query, key] matrices using the activation-store layout.

    A namespace avoids depending on unrelated ActivationStore constructor fields.
    Only the attributes accessed by this component are needed here.
    """
    piece_offsets: list[int] = [0]
    for scores in piece_scores:
        piece_offsets.append(piece_offsets[-1] + scores.shape[1])

    activations: dict[ActivationType, torch.Tensor] = {
        "attn_scores": torch.cat(
            [scores.flatten(start_dim=1) for scores in piece_scores], dim=1
        )
    }
    return cast(
        ActivationStore,
        SimpleNamespace(
            activations=activations,
            piece_offsets=piece_offsets,
        ),
    )


def test_attn_scores_uses_right_query_and_left_key(
    registry: PolyprobeRegistry,
) -> None:
    component = registry.get_probe_component_type("AttnScoresProbeComponent")()
    # Rows are queries; columns are keys. The matrix is deliberately asymmetric.
    store: ActivationStore = _activation_store(
        [torch.tensor([[[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]])]
    )
    pairs: torch.Tensor = torch.tensor([[1, 2], [0, 1], [2, 2], [0, 2]])

    actual: torch.Tensor = component.build_output(store, [pairs], heads=[0])

    expected: torch.Tensor = torch.tensor([[[21.0], [10.0], [22.0], [20.0]]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_attn_scores_handles_multiple_unequal_piece_lengths(
    registry: PolyprobeRegistry,
) -> None:
    component = registry.get_probe_component_type("AttnScoresProbeComponent")()
    # Lengths 2, 3, 1 give token offsets [0, 2, 5, 6], but score offsets
    # [0, 4, 13, 14]. Each piece has a distinct range of values.
    store: ActivationStore = _activation_store(
        [
            torch.tensor([[[0.0, 1.0], [10.0, 11.0]]]),
            torch.tensor(
                [
                    [
                        [100.0, 101.0, 102.0],
                        [110.0, 111.0, 112.0],
                        [120.0, 121.0, 122.0],
                    ]
                ]
            ),
            torch.tensor([[[200.0]]]),
        ]
    )
    pairs: list[torch.Tensor] = [
        torch.tensor([[0, 1], [1, 1]]),
        torch.tensor([[1, 2], [0, 0], [0, 2]]),
        torch.tensor([[0, 0]]),
    ]

    actual: torch.Tensor = component.build_output(store, pairs, heads=[0])

    expected: torch.Tensor = torch.tensor(
        [[[10.0], [11.0], [121.0], [100.0], [120.0], [200.0]]]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_attn_scores_preserves_requested_head_selection_and_order(
    registry: PolyprobeRegistry,
) -> None:
    component = registry.get_probe_component_type("AttnScoresProbeComponent")()
    store: ActivationStore = _activation_store(
        [
            torch.tensor(
                [
                    [[0.0, 1.0], [10.0, 11.0]],
                    [[100.0, 101.0], [110.0, 111.0]],
                    [[200.0, 201.0], [210.0, 211.0]],
                ]
            )
        ]
    )
    pairs: torch.Tensor = torch.tensor([[1, 1], [0, 1], [0, 0]])

    actual: torch.Tensor = component.build_output(store, [pairs], heads=[2, 0])

    expected: torch.Tensor = torch.tensor(
        [[[211.0], [210.0], [200.0]], [[11.0], [10.0], [0.0]]]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [[0], [2, 0]])
def test_attn_scores_returns_full_expected_shape(
    registry: PolyprobeRegistry, heads: list[int]
) -> None:
    component = registry.get_probe_component_type("AttnScoresProbeComponent")()
    store: ActivationStore = _activation_store(
        [torch.zeros(3, 2, 2), torch.zeros(3, 3, 3)]
    )
    pairs: list[torch.Tensor] = [torch.tensor([[0, 1]]), torch.tensor([[1, 2], [0, 0]])]

    actual: torch.Tensor = component.build_output(store, pairs, heads=heads)

    assert actual.shape == (len(heads), 3, 1)


@pytest.mark.parametrize(
    "component_name, query_key, key_key",
    [
        ("QxKProbeComponent", "q", "k"),
        ("RotQxRotKProbeComponent", "rot_q", "rot_k"),
    ],
)
def test_query_key_product_values(
    registry: PolyprobeRegistry,
    component_name: str,
    query_key: ActivationType,
    key_key: ActivationType,
) -> None:
    component = registry.get_probe_component_type(component_name)()
    # Shape: [head, token, feature]. Deliberately distinct queries and keys
    # make reversed token positions and incorrect head selection detectable.
    queries: torch.Tensor = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    )
    keys: torch.Tensor = torch.tensor(
        [
            [[10.0, 20.0], [30.0, 40.0]],
            [[50.0, 60.0], [70.0, 80.0]],
        ]
    )
    # Supply only the required activation keys, including rot_q/rot_k for
    # the rotated case. No language-model encoding is needed.
    activations: dict[ActivationType, torch.Tensor] = {
        query_key: queries,
        key_key: keys,
    }
    store: ActivationStore = cast(
        ActivationStore,
        SimpleNamespace(
            activations=activations,
            piece_offsets=[0, 2],
        ),
    )
    pairs: torch.Tensor = torch.tensor([[0, 1], [1, 1], [0, 0]])

    actual: torch.Tensor = component.build_output(store, [pairs], heads=[1, 0])

    # For each requested head, multiply the RIGHT query by the LEFT key.
    # E.g. head 1, pair (0, 1): [7, 8] * [50, 60] = [350, 480].
    expected: torch.Tensor = torch.tensor(
        [
            [[350.0, 480.0], [490.0, 640.0], [250.0, 360.0]],
            [[30.0, 80.0], [90.0, 160.0], [10.0, 40.0]],
        ]
    )
    assert actual.shape == (2, 3, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
