# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from polyprobe import util
from polyprobe.activations import ActivationStore
from polyprobe.document import DocumentPiece
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import PolyprobeLabelModel
from polyprobe.probe_components.probe_component import ProbeComponent
from polyprobe.probes.probe import Probe
from polyprobe.util import (
    describe_head_index,
    get_index_of_first_head_on_or_above_layer,
)


@pytest.fixture
def head_infos() -> list[tuple[int, int]]:
    return [(layer, head) for layer in range(4) for head in range(32)]


@pytest.mark.parametrize(
    "index, description",
    [
        (0, "0.0"),
        (1, "0.1"),
        (31, "0.31"),
        (32, "1.0"),
        (104, "3.8"),
    ],
)
def test_describe_head_index(
    index: int, description: str, head_infos: list[tuple[int, int]]
) -> None:

    assert describe_head_index(index, head_infos) == description


@pytest.mark.parametrize(
    "head_infos, layer, is_end, error, index",
    [
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 0, False, False, 0),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 0, True, False, 0),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 1, False, False, 2),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 1, True, False, 2),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 8, False, False, 4),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 8, True, False, 4),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 9, False, False, 5),
        ([(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)], 9, True, False, 5),
        ([(0, 0), (0, 1), (1, 0), (1, 3)], 2, False, True, None),
        ([(0, 0), (0, 1), (1, 0), (1, 3)], 2, True, False, 4),
        ([(0, 0), (0, 1), (1, 0), (1, 3)], 3, False, True, None),
        ([(0, 0), (0, 1), (1, 0), (1, 3)], 3, True, True, None),
        ([(0, 0), (0, 1), (1, 0), (1, 3)], 20, False, True, None),
        ([(0, 0), (0, 1), (1, 0), (1, 3)], 20, True, True, None),
    ],
)
def test_get_indices_in_layer(
    head_infos: list[tuple[int, int]],
    layer: int,
    is_end: bool,
    error: bool,
    index: int | None,
) -> None:
    if error:
        with pytest.raises(ValueError):
            get_index_of_first_head_on_or_above_layer(head_infos, layer, is_end)
    else:
        assert (
            get_index_of_first_head_on_or_above_layer(head_infos, layer, is_end)
            == index
        )


@pytest.mark.parametrize("index", [-129, -1, 128, 129, 2000])
def test_describe_head_index_rejects_invalid_indices(
    index: int, head_infos: list[tuple[int, int]]
) -> None:
    with pytest.raises(ValueError, match="Head index"):
        describe_head_index(index, head_infos)


@pytest.mark.parametrize("is_end", [False, True])
@pytest.mark.parametrize("layer, expected", [(2, 4), (7, 4), (-1, 0)])
def test_get_head_index_in_layer_gaps(is_end: bool, layer: int, expected: int) -> None:
    heads = [(0, 0), (0, 1), (1, 0), (1, 3), (8, 7), (9, 9)]
    assert get_index_of_first_head_on_or_above_layer(heads, layer, is_end) == expected


@pytest.mark.parametrize(
    "sizes, expected",
    [([], [0]), ([3], [0, 3]), ([3, 0, 2], [0, 3, 3, 5]), ([0, 0], [0, 0, 0])],
)
def test_get_index_tuple_boundaries(sizes: list[int], expected: list[int]) -> None:
    tensors = [torch.empty((size, 2), dtype=torch.long) for size in sizes]
    assert util.get_index_tuple_boundaries(tensors) == expected


@pytest.mark.parametrize(
    "boundaries, budget, start, max_docs, expected",
    [
        ([0, 3, 7, 9], 7, 0, None, 2),  # Exact fit.
        ([0, 3, 7, 9], 6, 0, None, 1),
        ([0, 3, 7, 9], 6, 1, None, 3),  # Nonzero start.
        ([0, 3, 7, 9], 100, 0, None, 3),
        ([0, 3, 7, 9], 100, 0, 1, 1),
        ([0, 3, 7, 9], 100, 1, 1, 2),
        ([0, 3, 7, 9], 100, 1, 10, 3),
        ([0, 0, 3, 3, 7], 3, 0, None, 3),  # Zero-tuple pieces.
        ([0, 0, 0], 1, 0, None, 2),
    ],
)
def test_get_batch_end(
    boundaries: list[int], budget: int, start: int, max_docs: int | None, expected: int
) -> None:
    assert util.get_batch_end(boundaries, budget, start, max_docs) == expected


@pytest.mark.parametrize("start", [0, 1])
def test_get_batch_end_rejects_oversized_piece(start: int) -> None:
    with pytest.raises(ValueError, match="single document piece"):
        util.get_batch_end([0, 8, 16], 7, start)


MIB = 1024 * 1024


@pytest.fixture
def cgroup_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect only util's cgroup paths; never read the host's actual limits."""

    def cgroup_path(path: str) -> Path:
        return tmp_path / Path(path).name

    monkeypatch.setattr(util, "Path", cgroup_path)
    monkeypatch.setattr(
        util.psutil,  # type: ignore[attr-defined]
        "virtual_memory",
        Mock(return_value=SimpleNamespace(available=1000 * MIB)),
    )
    return tmp_path


@pytest.mark.parametrize(
    "limit, current, expected",
    [
        (None, None, 700),
        ("200", None, 700),
        (None, "50", 700),
        ("max", "50", 700),
        ("200", "50", 105),
        ("2000", "50", 700),
        ("200", "200", 0),
        ("200", "250", 0),
        ("0", "0", 0),
        ("bad", "50", 700),
        ("200", "bad", 700),
    ],
)
def test_cpu_memory_budget(
    cgroup_dir: Path, limit: str | None, current: str | None, expected: int
) -> None:
    for filename, value in [("memory.max", limit), ("memory.current", current)]:
        if value is not None:
            text = str(int(value) * MIB) if value.isdecimal() else value
            (cgroup_dir / filename).write_text(f" {text}\n")
    assert util.get_maximum_tensor_mebibytes(torch.device("cpu")) == expected


@pytest.mark.parametrize("filename", ["memory.max", "memory.current"])
@pytest.mark.parametrize("error_type", [PermissionError, FileNotFoundError])
def test_cgroup_read_failure_falls_back(
    cgroup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    error_type: type[OSError],
) -> None:
    (cgroup_dir / "memory.max").write_text(str(200 * MIB))
    (cgroup_dir / "memory.current").write_text(str(50 * MIB))
    original_read_text = Path.read_text

    def read_text(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if path.name == filename:
            raise error_type("unreadable cgroup file")
        return original_read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert util.get_maximum_tensor_mebibytes(torch.device("cpu")) == 700


@pytest.mark.parametrize(
    "free, total, allocated, reserved, expected",
    [
        (100, 1000, 100, 300, 300),  # Reusable cache is added to free memory.
        (900, 1000, 100, 200, 700),  # CPU budget constrains GPU budget.
        (20, 1000, 100, 100, 20),  # No MEMORY_QUOTIENT applied to CUDA memory.
        (20, 1000, 200, 100, 20),  # Negative cache headroom is clamped.
        (20, 100, 0, 200, 100),  # Never exceed total GPU memory.
    ],
)
def test_cuda_memory_budget(
    cgroup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    free: int,
    total: int,
    allocated: int,
    reserved: int,
    expected: int,
) -> None:
    device = torch.device("cuda:1")
    mem_info = Mock(return_value=(free * MIB, total * MIB))
    allocated_mock = Mock(return_value=allocated * MIB)
    reserved_mock = Mock(return_value=reserved * MIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_info)
    monkeypatch.setattr(torch.cuda, "memory_allocated", allocated_mock)
    monkeypatch.setattr(torch.cuda, "memory_reserved", reserved_mock)
    assert util.get_maximum_tensor_mebibytes(device) == expected
    for method in (mem_info, allocated_mock, reserved_mock):
        method.assert_called_once_with(device)


@pytest.mark.parametrize(
    "recommended, allocated, expected",
    [(500, 100, 280), (2000, 0, 700), (100, 100, 0), (100, 110, 0)],
)
def test_mps_memory_budget(
    cgroup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    recommended: int,
    allocated: int,
    expected: int,
) -> None:
    monkeypatch.setattr(
        torch.mps, "recommended_max_memory", Mock(return_value=recommended * MIB)
    )
    monkeypatch.setattr(
        torch.mps, "driver_allocated_memory", Mock(return_value=allocated * MIB)
    )
    assert util.get_maximum_tensor_mebibytes(torch.device("mps")) == expected


@pytest.mark.parametrize(
    "device_type, budget, byte_width, dimension, expected",
    [
        ("cpu", 2, 4, 1, 524288),
        ("cuda", 2, 4, 1, 524288),
        ("cpu", 0, 4, 1, 1),
        ("cpu", 1, 2 * MIB, 1, 1),
        ("mps", 2, 4, 1, 524288),
        ("mps", 2, 4, 8192, 262143),  # INT_MAX dimension limit wins.
    ],
)
def test_get_probe_input_capacity(
    device_type: str, budget: int, byte_width: int, dimension: int, expected: int
) -> None:
    probe = Mock()
    probe.get_total_component_byte_width.return_value = byte_width
    probe.get_total_component_input_dimension.return_value = dimension
    constructor = Mock(return_value=probe)
    store = Mock(spec=ActivationStore)
    encoder = Mock(spec=LMEncoder)
    encoder.head_infos = [(0, 0)]
    device = torch.device(device_type)
    assert (
        util.get_probe_input_capacity(
            cast(ActivationStore, store),
            cast(LMEncoder, encoder),
            cast(type[Probe], constructor),
            {},
            [],
            budget,
            device,
        )
        == expected
    )
    constructor.assert_called_once_with([], [0], encoder.head_infos, device)


@pytest.mark.parametrize(
    "offsets, tuples, order, expected",
    [
        ([(0, 5), (6, 11)], [(0, 0), (1, 1)], (1, 0), "world (6: 11) -> hello (0: 5)"),
        ([(0, 5), (6, 11)], [(0, 1)], (0,), "hello world (0: 11)"),
        ([(0, 0)], [(0, 0)], (0,), "<special char> (0: 0)"),
        ([(0, 0), (0, 5)], [(0, 1)], (0,), "<special char> hello (0: 5)"),
        ([(0, 5), (5, 5)], [(0, 1)], (0,), "hello <special char> (0: 5)"),
        (
            [(0, 0), (0, 5), (5, 5)],
            [(0, 2)],
            (0,),
            "<special char> hello <special char> (0: 5)",
        ),
    ],
)
def test_activation_tuple_representation(
    offsets: list[tuple[int, int]],
    tuples: list[tuple[int, int]],
    order: tuple[int, ...],
    expected: str,
) -> None:
    piece = Mock(spec=DocumentPiece)
    piece.text = "hello world"
    piece.lm_offsets = offsets
    assert (
        util.get_activation_tuples_representation(
            cast(DocumentPiece, piece), tuples, order
        )
        == expected
    )


def test_required_activation_types_union() -> None:
    # Opaque sentinels keep the test independent of ActivationType's members.
    first = object()
    second = object()
    component_a = Mock(spec=ProbeComponent)
    component_b = Mock(spec=ProbeComponent)
    component_a.get_required_activation_types.return_value = {first}
    component_b.get_required_activation_types.return_value = {first, second}
    assert util.get_required_activation_types(
        [cast(ProbeComponent, component_a), cast(ProbeComponent, component_b)]
    ) == {first, second}
    assert util.get_required_activation_types([]) == set()


def test_get_probe_components_preserves_requested_order() -> None:
    first = Mock(spec=ProbeComponent)
    second = Mock(spec=ProbeComponent)
    first_type = Mock(return_value=first)
    second_type = Mock(return_value=second)
    registry = Mock()
    registry.get_probe_component_type.side_effect = [first_type, second_type]
    assert util.get_probe_components(registry, ["first", "second"]) == [first, second]
    assert [
        call.args[0] for call in registry.get_probe_component_type.call_args_list
    ] == ["first", "second"]
    first_type.assert_called_once_with()
    second_type.assert_called_once_with()


def test_get_probe_components_empty() -> None:
    registry = Mock()
    assert util.get_probe_components(registry, []) == []
    registry.get_probe_component_type.assert_not_called()


def test_label_model_description_uses_selected_heads() -> None:
    model = Mock(spec=PolyprobeLabelModel)
    model.label = "example"
    model.order = (1, 0)
    model.probe_name = "probe"
    model.probe_kwargs = {"example": 1}
    model.probe_component_names = ["component"]
    model.pooler_name = "pooler"
    model.pooler_kwargs = {}
    model.index_tuple_selector_name = "selector"
    model.index_tuple_selector_kwargs = {}
    model.truther_name = "truther"
    model.truther_kwargs = {}
    model.scorer_name = "scorer"
    model.scorer_kwargs = {}
    model.head_nums = [2, 0, 1]
    model.num_head_results_to_pool = 2
    assert util.get_label_model_description_log_lines(
        cast(PolyprobeLabelModel, model), [(0, 0), (0, 1), (1, 0)]
    ) == [
        "Label model for label example and order (1, 0)",
        "Probe probe with kwargs {'example': 1}",
        "Probe components ['component']",
        "Pooler pooler with kwargs {}",
        "Index tuple selector selector with kwargs {}",
        "Truther truther with kwargs {}",
        "Scorer scorer with kwargs {}",
        "Using 2 heads: 1.0; 0.0",
    ]


@pytest.mark.parametrize("label", ["nsubj", "subject/nominal", "主語"])
def test_plot_filenames_stay_in_output_directory(tmp_path: Path, label: str) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    model = Mock(spec=PolyprobeLabelModel)
    model.label = label
    model.order = (0, 1)
    model.head_nums = [0]
    model.num_head_results_to_pool = 1
    model.unpooled_evaluation_scores = {"train": [0.8], "dev": [0.7], "test": [0.6]}
    model.pooled_evaluation_scores = model.unpooled_evaluation_scores
    model.num_positive_index_tuples = {"train": 4, "dev": 2, "test": 2}
    model.positive_prevalences = {"train": 0.1, "dev": 0.1, "test": 0.1}

    output_dir = tmp_path / "plots"
    util.plot_label_model_evaluation_curves(
        output_dir, model, [(0, 0)], None, "average precision"
    )

    files = sorted(path for path in tmp_path.rglob("*") if path.is_file())
    assert len(files) == 2
    assert all(path.parent == output_dir for path in files)
    assert {path.suffix for path in files} == {".png", ".svg"}
    assert files[0].stem == files[1].stem
    if label == "nsubj":
        assert files[0].stem == "nsubj-0-1"
    else:
        assert files[0].stem.startswith("label-model.")
