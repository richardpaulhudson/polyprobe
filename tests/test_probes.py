# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Protocol, cast

import pytest
import torch
from torch import Tensor, nn

from polyprobe.activations import ActivationStore, ActivationType
from polyprobe.document import DocumentPieceList
from polyprobe.manager import PolyprobeManager
from polyprobe.probe_components.probe_component import ProbeComponent
from polyprobe.registry import PolyprobeRegistry
from polyprobe.util import get_probe_components


@pytest.mark.model
def test_probes_only_selected_pairs(
    registry: PolyprobeRegistry,
    manager: PolyprobeManager,
    english_nonsense: DocumentPieceList,
    english_nonsense_activations: ActivationStore,
    device: torch.device,
) -> None:
    head_infos = manager.lm_encoder.head_infos
    probe = registry.get_probe_type("LinearProbe")(
        get_probe_components(registry, ["LeftKProbeComponent", "RightQProbeComponent"]),
        [1, 1],
        head_infos,
        device,
    )
    assert probe.get_required_activation_types() == {"q", "k"}
    piece = english_nonsense.pieces[0]
    index_tuple_selector = registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )()
    index_tuples = index_tuple_selector.get_index_tuples(piece, 2)
    index_tuples = index_tuples[[6, 7, 8]]
    built_input = probe.build_input(english_nonsense_activations, [index_tuples]).to(
        device
    )
    assert index_tuples.ndim == 2 and index_tuples.shape[1] == 2
    assert built_input.shape == (2, 3, 256)
    assert cast(Tensor, probe.weights).shape[0] == 2
    assert probe(built_input).shape == (2, 3)
    # Same first tuple index within pairs => same first 128 dims
    for first_pair_idx in index_tuples[:, 0].unique():  # type: ignore[no-untyped-call]
        input_idx = torch.where(index_tuples[:, 0] == first_pair_idx)[0]
        group = built_input[:, input_idx, :128]  # [N, group_size, 128]
        expected = group[:, :1, :]  # [N, 1, 128]
        assert torch.equal(
            group, expected.expand_as(group)
        ), f"Mismatch in first 128 dims for first pair value {first_pair_idx.item()}"


@pytest.mark.model
@pytest.mark.parametrize(
    "probe_name, probe_kwargs, weights_size, device_name",
    [
        ("LinearProbe", {}, 513, "cpu"),
        ("LinearProbe", {}, 513, "cuda"),
        ("LinearProbe", {}, 513, "mps"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (1, 2)}, 1029, "cpu"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (1, 2)}, 1029, "cuda"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (1, 2)}, 1029, "mps"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (2, 2)}, 1035, "cpu"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (2, 2)}, 1035, "cuda"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (2, 2)}, 1035, "mps"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (3, 2)}, 1041, "cpu"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (3, 2)}, 1041, "cuda"),
        ("DenseFeedForwardProbe", {"hidden_layer_shape": (3, 2)}, 1041, "mps"),
    ],
)
def test_component_combination_and_probe_types(
    registry: PolyprobeRegistry,
    manager: PolyprobeManager,
    english_nonsense: DocumentPieceList,
    probe_name: str,
    probe_kwargs: dict[str, Any],
    weights_size: int,
    device_name: str,
) -> None:
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if device_name == "mps" and not torch.mps.is_available():
        pytest.skip("MPS is not available")
    device = torch.device(device_name)
    head_infos = manager.lm_encoder.head_infos
    probe_components = get_probe_components(
        registry,
        [
            "LeftKProbeComponent",
            "LeftVProbeComponent",
            "RightQProbeComponent",
            "QxKProbeComponent",
        ],
    )
    probe = registry.get_probe_type(probe_name)(
        probe_components, (1, 4), head_infos, device, seed=47, **probe_kwargs
    )
    assert probe.get_required_activation_types() == {"k", "v", "q"}
    piece = english_nonsense.pieces[0]
    index_tuple_selector = registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )()
    index_tuples = index_tuple_selector.get_index_tuples(piece, 2)
    activation_store = manager.lm_encoder.encode(
        [piece], probe.get_required_activation_types(), 7, None
    )
    built_input = probe.build_input(activation_store, [index_tuples]).to(device)
    assert built_input.shape[2] == 512
    assert cast(Tensor, probe.weights).shape == (3, weights_size)

    # Same first tuple index within index_tuples => same first 256 (keys + values)
    for first_pair_idx in index_tuples[:, 0].unique():  # type: ignore[no-untyped-call]
        input_idx = torch.where(index_tuples[:, 0] == first_pair_idx)[0]
        group = built_input[:, input_idx, :256]  # [N, group_size, 256]
        expected = group[:, :1, :]  # [N, 1, 256]
        assert torch.equal(
            group, expected.expand_as(group)
        ), f"Mismatch in first 256 dims for first pair value {first_pair_idx.item()}"

    # Same first tuple index within index_tuples => same second dims 256 to 384 (queries)
    for second_pair_idx in index_tuples[:, 1].unique():  # type: ignore[no-untyped-call]
        input_idx = torch.where(index_tuples[:, 1] == second_pair_idx)[0]
        group = built_input[:, input_idx, 256:384]  # [N, group_size, 128]
        expected = group[:, :1, :]  # [N, 1, 128]
        assert torch.equal(
            group, expected.expand_as(group)
        ), f"Mismatch in dims 256-384 for second pair value {second_pair_idx.item()}"


@pytest.mark.model
@pytest.mark.parametrize(
    "probe_kwargs, error_type",
    [
        ({}, TypeError),
        ({"some_other_param": 2}, TypeError),
        ({"hidden_layer_shape": (2)}, ValueError),
        ({"hidden_layer_shape": (2, 5, 6)}, ValueError),
        ({"hidden_layer_shape": "hi"}, ValueError),
        ({"hidden_layer_shape": (0, 1)}, ValueError),
        ({"hidden_layer_shape": (-2, 5)}, ValueError),
    ],
)
def test_dense_feed_forward_illegal_kwargs(
    registry: PolyprobeRegistry,
    manager: PolyprobeManager,
    probe_kwargs: dict[str, Any],
    error_type: type[BaseException],
) -> None:
    head_infos = manager.lm_encoder.head_infos
    probe_components = get_probe_components(registry, ["LeftKProbeComponent"])
    with pytest.raises(error_type):
        registry.get_probe_type("DenseFeedForwardProbe")(
            probe_components,
            (1, 4),
            head_infos,
            torch.device("cpu"),
            seed=47,
            **probe_kwargs,
        )


class _Probe(Protocol):
    """Public probe interface used here, without assuming its module path."""

    weights: nn.Parameter | None
    heads: list[int]
    num_heads: int

    def __call__(self, inputs: Tensor) -> Tensor: ...
    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...
    def create_weights(self, input_dim: int) -> nn.Parameter: ...
    def build_input(
        self, activation_store: ActivationStore, index_tuples_list: list[Tensor]
    ) -> Tensor: ...
    def get_total_component_input_dimension(
        self, activation_store: ActivationStore
    ) -> int: ...
    def get_total_component_byte_width(
        self, activation_store: ActivationStore
    ) -> int: ...
    def get_required_activation_types(self) -> set[ActivationType]: ...


def _store(offsets: list[int]) -> ActivationStore:
    # The production method only reads piece_offsets. This deliberately minimal
    # double is cast at the boundary rather than pretending to be a full store.
    return cast(ActivationStore, SimpleNamespace(piece_offsets=offsets))


def _weights(probe: _Probe) -> nn.Parameter:
    # Reading through a helper also avoids stale mypy narrowing after build_input
    # mutates a weights attribute previously asserted to be None.
    parameter = probe.weights
    assert parameter is not None
    return parameter


class _Component:
    """Return caller-supplied features while recording the requested selection."""

    def __init__(
        self, output: torch.Tensor, activation_types: set[ActivationType] | None = None
    ) -> None:
        self.output = output
        self.activation_types: set[ActivationType] = activation_types or {"k"}
        self.calls: list[tuple[ActivationStore, list[Tensor], list[int]]] = []

    def get_output_dimension(self, store: ActivationStore) -> int:
        return self.output.shape[-1]

    def get_element_size(self, store: ActivationStore) -> int:
        return self.output.element_size()

    def get_required_activation_types(self) -> set[ActivationType]:
        return self.activation_types

    def check_arity(self, arity: int) -> None:
        if arity != 2:
            raise ValueError("Expected arity 2")

    def build_output(
        self, store: ActivationStore, index_tuples_list: list[Tensor], heads: list[int]
    ) -> Tensor:
        self.calls.append((store, index_tuples_list, list(heads)))
        return self.output


class _SecondComponent(_Component):
    pass


class _ProbeFactory:
    def __init__(self, registry: PolyprobeRegistry) -> None:
        self.registry = registry

    def __call__(
        self,
        kind: str = "LinearProbe",
        *,
        components: list[_Component] | None = None,
        heads: list[int] | tuple[int, int] | None = None,
        device: str = "cpu",
        weights: Tensor | None = None,
        seed: int | None = None,
        hidden_layer_shape: tuple[int, int] = (2, 3),
    ) -> _Probe:
        if components is None:
            components = [_Component(torch.ones(2, 3, 2))]
        if heads is None:
            heads = [2, 0]
        # Registry constructors accept probe-specific keyword arguments.
        kwargs: dict[str, Any] = {"weights": weights, "seed": seed}
        if kind == "DenseFeedForwardProbe":
            kwargs["hidden_layer_shape"] = hidden_layer_shape
        # The doubles implement exactly the component methods used by Probe.
        production_components = [cast(ProbeComponent, c) for c in components]
        return cast(
            _Probe,
            self.registry.get_probe_type(kind)(
                production_components,
                heads,
                [(0, i) for i in range(4)],
                torch.device(device),
                **kwargs,
            ),
        )


@pytest.fixture
def make_probe(registry: PolyprobeRegistry) -> _ProbeFactory:
    return _ProbeFactory(registry)


def _one_piece() -> tuple[ActivationStore, list[Tensor]]:
    return _store([0, 4]), [torch.tensor([[0, 1], [0, 2], [1, 3]])]


KINDS = ["LinearProbe", "DenseFeedForwardProbe"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_linear_forward_values(make_probe: _ProbeFactory, dtype: torch.dtype) -> None:
    probe = make_probe(weights=torch.tensor([[2.0, -1.0, 0.5], [-3.0, 4.0, -2.0]]))
    inputs = torch.tensor(
        [[[1.0, 2.0], [3.0, -1.0]], [[2.0, 1.0], [-1.0, 3.0]]], dtype=dtype
    )
    expected = torch.tensor([[0.5, 7.5], [-4.0, 13.0]])
    torch.testing.assert_close(probe(inputs), expected)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_neural_forward_matches_independent_modules(
    make_probe: _ProbeFactory, depth: int, dtype: torch.dtype
) -> None:
    # Build reference modules first; serialize their parameters into the probe's
    # documented per-head layout. Do not use the probe's slicing helpers.
    references: list[nn.Sequential] = []
    packed_heads: list[Tensor] = []
    for head in range(2):
        layers: list[nn.Module] = []
        packed: list[Tensor] = []
        for layer_index in range(depth + 1):
            in_dim = 2 if layer_index == 0 else 3
            out_dim = 1 if layer_index == depth else 3
            layer = nn.Linear(in_dim, out_dim)
            assert layer.bias is not None
            with torch.no_grad():
                layer.weight.copy_(
                    torch.arange(out_dim * in_dim).reshape(out_dim, in_dim) * 0.03
                    - 0.12
                    + head * 0.07
                    + layer_index * 0.02
                )
                layer.bias.copy_(torch.linspace(-0.1, 0.2, out_dim) + head * 0.05)
            packed.append(
                torch.cat([layer.weight, layer.bias[:, None]], dim=1).flatten()
            )
            layers.append(layer)
            if layer_index < depth:
                layers.append(nn.GELU())
        references.append(nn.Sequential(*layers))
        packed_heads.append(torch.cat(packed).detach())
    probe = make_probe(
        "DenseFeedForwardProbe",
        hidden_layer_shape=(depth, 3),
        weights=torch.stack(packed_heads),
    )
    inputs = torch.tensor(
        [
            [[-1.0, 0.5], [0.25, 2.0], [1.0, -2.0]],
            [[0.5, 1.0], [-2.0, 0.25], [3.0, -1.0]],
        ],
        dtype=dtype,
    )
    expected = torch.stack(
        [model(inputs[h].float()).squeeze(-1) for h, model in enumerate(references)]
    )
    torch.testing.assert_close(probe(inputs), expected)


@pytest.mark.parametrize("kind", KINDS)
def test_backward_and_optimizer_step(make_probe: _ProbeFactory, kind: str) -> None:
    probe = make_probe(kind, seed=47)
    store, tuples = _one_piece()
    inputs = probe.build_input(store, tuples)
    assert any(parameter is probe.weights for parameter in probe.parameters())
    optimizer = torch.optim.SGD(probe.parameters(), lr=0.1)
    parameter = _weights(probe)
    before = parameter.detach().clone()
    optimizer.zero_grad()
    loss = nn.functional.binary_cross_entropy_with_logits(
        probe(inputs), torch.ones(2, 3)
    )
    loss.backward()  # type: ignore[no-untyped-call]
    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all()
    assert torch.count_nonzero(parameter.grad) > 0
    optimizer.step()
    assert not torch.equal(parameter.detach(), before)


@pytest.mark.parametrize("kind", KINDS)
def test_build_input_concatenates_components_and_preserves_selection(
    make_probe: _ProbeFactory, kind: str
) -> None:
    # Distinct values at every head/row/feature detect swaps and overwrites.
    first = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    second = 100 + torch.arange(6, dtype=torch.float32).reshape(2, 3, 1)
    components: list[_Component] = [
        _Component(first, {"k"}),
        _SecondComponent(second, {"q", "k"}),
    ]
    probe = make_probe(kind, components=components, seed=47)
    store = _store([0, 3, 7])
    tuples = [torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 3]])]
    actual = probe.build_input(store, tuples)
    torch.testing.assert_close(actual, torch.cat([first, second], dim=-1))
    assert probe.get_total_component_input_dimension(store) == 3
    assert probe.get_total_component_byte_width(store) == 12
    assert probe.get_required_activation_types() == {"k", "q"}
    for component in components:
        assert len(component.calls) == 1
        seen_store, seen_tuples, seen_heads = component.calls[0]
        assert seen_store is store
        assert seen_tuples is tuples
        assert seen_heads == [2, 0]


@pytest.mark.parametrize("kind", KINDS)
def test_build_input_preserves_parameter_across_calls(
    make_probe: _ProbeFactory, kind: str
) -> None:
    probe = make_probe(kind, seed=47)
    store, tuples = _one_piece()
    initial_weights = probe.weights
    assert initial_weights is None
    probe.build_input(store, tuples)
    parameter = _weights(probe)
    with torch.no_grad():
        parameter.add_(0.25)
    snapshot = parameter.detach().clone()
    probe.build_input(store, tuples)
    assert probe.weights is parameter
    torch.testing.assert_close(probe.weights, snapshot)


@pytest.mark.parametrize("kind", KINDS)
def test_supplied_weights_are_preserved_and_need_no_seed(
    make_probe: _ProbeFactory, kind: str
) -> None:
    original = make_probe(kind, seed=47)
    supplied = original.create_weights(2).detach().clone()
    probe = make_probe(kind, weights=supplied, seed=None)
    parameter = probe.weights
    store, tuples = _one_piece()
    probe.build_input(store, tuples)
    assert probe.weights is parameter
    torch.testing.assert_close(probe.weights, supplied)


@pytest.mark.parametrize("kind", KINDS)
def test_build_input_rejects_wrong_supplied_weight_width(
    make_probe: _ProbeFactory, kind: str
) -> None:
    probe = make_probe(kind, weights=torch.zeros(2, 1))
    store, tuples = _one_piece()
    with pytest.raises(ValueError, match="weights have shape"):
        probe.build_input(store, tuples)


@pytest.mark.parametrize("kind", KINDS)
def test_build_input_rejects_changed_input_dimension(
    make_probe: _ProbeFactory, kind: str
) -> None:
    component = _Component(torch.ones(2, 3, 2))
    probe = make_probe(kind, components=[component], seed=47)
    store, tuples = _one_piece()
    probe.build_input(store, tuples)
    component.output = torch.ones(2, 3, 4)
    with pytest.raises(ValueError, match="weights have shape"):
        probe.build_input(store, tuples)


def test_neural_seed_reproducibility(make_probe: _ProbeFactory) -> None:
    first = make_probe("DenseFeedForwardProbe", seed=47).create_weights(2)
    same = make_probe("DenseFeedForwardProbe", seed=47).create_weights(2)
    different = make_probe("DenseFeedForwardProbe", seed=48).create_weights(2)
    assert torch.equal(first, same)
    assert not torch.equal(first, different)


def test_neural_initialization_does_not_change_global_rng(
    make_probe: _ProbeFactory,
) -> None:
    probe = make_probe("DenseFeedForwardProbe", seed=47)
    state = torch.random.get_rng_state().clone()
    probe.create_weights(2)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_neural_initialization_requires_seed(make_probe: _ProbeFactory) -> None:
    probe = make_probe("DenseFeedForwardProbe")
    store, tuples = _one_piece()
    with pytest.raises(ValueError, match="seed is required"):
        probe.build_input(store, tuples)


@pytest.mark.parametrize(
    "shape", [(1, 0), (1, -1), (1, 2.5), (True, 2), (2, False), (2,), [2, 3]]
)
def test_additional_invalid_hidden_layer_shapes(
    make_probe: _ProbeFactory, shape: object
) -> None:
    with pytest.raises(ValueError, match="hidden_layer_shape"):
        make_probe(
            "DenseFeedForwardProbe", hidden_layer_shape=cast(tuple[int, int], shape)
        )


def test_empty_components_rejected(make_probe: _ProbeFactory) -> None:
    with pytest.raises(ValueError, match="No probe components"):
        make_probe(components=[])


def test_duplicate_component_types_rejected(make_probe: _ProbeFactory) -> None:
    with pytest.raises(ValueError, match="duplicate probe components"):
        make_probe(
            components=[
                _Component(torch.ones(2, 3, 1)),
                _Component(torch.ones(2, 3, 2)),
            ]
        )


@pytest.mark.parametrize(
    "offsets, tuples, message",
    [
        ([0, 4, 8], [torch.tensor([[0, 1]])], "Length mismatch"),
        ([0], [], "No activations"),
        ([0, 4], [torch.tensor([[0]])], "Expected arity 2"),
    ],
)
def test_build_input_invalid_piece_counts_and_arity(
    make_probe: _ProbeFactory, offsets: list[int], tuples: list[Tensor], message: str
) -> None:
    component = _Component(torch.ones(2, 3, 2))
    probe = make_probe(components=[component])
    with pytest.raises(ValueError, match=message):
        probe.build_input(_store(offsets), tuples)
    assert not component.calls
    assert probe.weights is None


@pytest.mark.parametrize("heads, expected", [([2, 0], [2, 0]), ((1, 4), [1, 2, 3])])
def test_head_selection_normalization(
    make_probe: _ProbeFactory, heads: list[int] | tuple[int, int], expected: list[int]
) -> None:
    probe = make_probe(heads=heads)
    assert probe.heads == expected
    assert probe.num_heads == len(expected)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device_name", ["cpu", "cuda", "mps"])
def test_forward_on_available_devices(
    make_probe: _ProbeFactory, kind: str, device_name: str
) -> None:
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    # Initialize on CPU so this specifically tests transfer and forward, independently
    # of whether a backend supports torch.Generator (covered by the existing tests).
    cpu_probe = make_probe(kind, seed=47)
    weights = cpu_probe.create_weights(2).detach()
    inputs = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2) / 10
    reference = make_probe(kind, weights=weights)(inputs)
    probe = make_probe(kind, device=device_name, weights=weights)
    output = probe(inputs.to(device_name))
    assert output.shape == (2, 3)
    assert output.device.type == device_name
    assert _weights(probe).device.type == device_name
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.cpu(), reference, rtol=1e-4, atol=1e-5)
