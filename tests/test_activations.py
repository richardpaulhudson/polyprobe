# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, TypeAlias, cast

import pytest
import torch
from common import MATRIX_TYPES, assert_piece_slice, document_piece_list
from torch import Tensor

from polyprobe.activations import (
    ACTIVATION_TYPES,
    ActivationStore,
    ActivationType,
    MemoryBackedActivationStore,
)
from polyprobe.document import DocumentPiece
from polyprobe.manager import PolyprobeManager

StoreEnvironment: TypeAlias = tuple[list[DocumentPiece], Path]
StoreOperation: TypeAlias = Literal["read", "write"]


def check_almost_equal(tensor1: Tensor, tensor2: Tensor) -> None:
    assert torch.allclose(
        tensor1,
        tensor2.to(
            dtype=tensor1.dtype,
            device=tensor1.device,
        ),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.model
@pytest.mark.parametrize(
    "activation_types",
    [
        {"k", "attn_scores"},
        {"k", "v", "attn_scores"},
        {"attn_scores"},
        {"k"},
    ],
)
def test_memory_activation_store(
    manager: PolyprobeManager,
    activation_types: set[ActivationType],
) -> None:

    main_document = document_piece_list(
        "The first sentence. The second sentence. The third sentence. The fourth sentence. The fifth sentence. And the sixth sentence.",
        manager.lm_encoder,
    )
    example_document_piece = manager.lm_encoder.create_document_piece("test", "")
    example_activation_store = manager.lm_encoder.encode(
        [example_document_piece], activation_types, None, None
    )
    with MemoryBackedActivationStore(
        example_activation_store, main_document.pieces
    ) as mmas:
        first_part_activation_store = manager.lm_encoder.encode(
            main_document.pieces[:3], activation_types, None, None
        )
        assert first_part_activation_store.piece_offsets == [0, 4, 8, 12]
        second_part_activation_store = manager.lm_encoder.encode(
            main_document.pieces[3:], activation_types, None, None
        )
        assert second_part_activation_store.piece_offsets == [0, 4, 8, 13]
        mmas.write(first_part_activation_store, 0, 3)
        mmas.write(second_part_activation_store, 3, 6)
        initial_piece_read_activation_store = mmas.read(0, 1)
        multi_piece_read_activation_store = mmas.read(1, 4)
        final_piece_read_activation_store = mmas.read(5, 6)
        all_piece_read_activation_store = mmas.read(0, 6)

        assert initial_piece_read_activation_store.piece_offsets == [0, 4]
        assert (
            set(initial_piece_read_activation_store.activations.keys())
            == activation_types
        )
        if "k" in activation_types:
            check_almost_equal(
                first_part_activation_store.activations["k"][:, :4, :],
                initial_piece_read_activation_store.activations["k"],
            )
            check_almost_equal(
                first_part_activation_store.activations["k"][:, 4:12, :],
                multi_piece_read_activation_store.activations["k"][:, :8, :],
            )
            check_almost_equal(
                first_part_activation_store.activations["k"],
                all_piece_read_activation_store.activations["k"][:, :12, :],
            )
            check_almost_equal(
                second_part_activation_store.activations["k"][:, :4, :],
                multi_piece_read_activation_store.activations["k"][:, 8:, :],
            )
            check_almost_equal(
                second_part_activation_store.activations["k"][:, 8:, :],
                final_piece_read_activation_store.activations["k"],
            )
            check_almost_equal(
                second_part_activation_store.activations["k"],
                all_piece_read_activation_store.activations["k"][:, 12:, :],
            )
        if "v" in activation_types:
            check_almost_equal(
                first_part_activation_store.activations["v"][:, :4, :],
                initial_piece_read_activation_store.activations["v"],
            )
        if "attn_scores" in activation_types:
            check_almost_equal(
                first_part_activation_store.activations["attn_scores"][:, :16],
                initial_piece_read_activation_store.activations["attn_scores"],
            )

        assert multi_piece_read_activation_store.piece_offsets == [0, 4, 8, 12]
        assert final_piece_read_activation_store.piece_offsets == [0, 5]
        assert all_piece_read_activation_store.piece_offsets == [
            0,
            4,
            8,
            12,
            16,
            20,
            25,
        ]


@pytest.mark.model
def test_memory_activation_store_error_no_pieces(
    manager: PolyprobeManager,
) -> None:

    example_document_piece = manager.lm_encoder.create_document_piece("test", "")
    example_activation_store = manager.lm_encoder.encode(
        [example_document_piece], {"v"}, None, None
    )

    with pytest.raises(ValueError):
        with MemoryBackedActivationStore(example_activation_store, []):
            pass


@pytest.mark.model
@pytest.mark.parametrize("operation", ["read", "write"])
@pytest.mark.parametrize(
    "start, end",
    [
        (-1, 0),
        (-1, 1),
        (0, 4),
        (6, 8),
        (9, 6),
        (2, 1),
        (1, 1),
    ],
)
def test_integration_store_rejects_each_invalid_range(
    manager: PolyprobeManager,
    pieces: list[DocumentPiece],
    operation: StoreOperation,
    start: int,
    end: int,
) -> None:
    reference = manager.lm_encoder.encode(pieces, {"v"}, None, None)

    with MemoryBackedActivationStore(reference, pieces) as store:
        store.write(reference, 0, len(pieces))

        with pytest.raises(IndexError):
            if operation == "read":
                store.read(start, end)
            else:
                store.write(reference, start, end)


@pytest.mark.model
def test_integration_ragged_store_round_trip_all_activation_types(
    manager: PolyprobeManager,
    pieces: list[DocumentPiece],
    supported_types: set[ActivationType],
) -> None:
    reference = manager.lm_encoder.encode(pieces, supported_types, None, None)
    lengths = [
        b - a for a, b in zip(reference.piece_offsets, reference.piece_offsets[1:])
    ]
    assert len(set(lengths)) > 1, "This regression needs unequal token lengths"
    first = manager.lm_encoder.encode(pieces[:2], supported_types, None, None)
    second = manager.lm_encoder.encode(pieces[2:], supported_types, None, None)
    with MemoryBackedActivationStore(first, pieces) as store:
        # Write in reverse order to expose accidental append-only behavior.
        store.write(second, 2, 3)
        store.write(first, 0, 2)
        for start, end in [(0, 1), (1, 3), (2, 3), (0, 3)]:
            assert_piece_slice(store.read(start, end), reference, start, end)


def _synthetic_store(
    lengths: Sequence[int] = (2, 3, 1),
    kinds: Sequence[ActivationType] = ("q", "pattern"),
    head_dtype: torch.dtype = torch.float32,
    matrix_dtype: torch.dtype = torch.float32,
) -> ActivationStore:
    total_tokens = sum(lengths)
    total_matrix = sum(length * length for length in lengths)
    activations: dict[ActivationType, Tensor] = {}
    for index, kind in enumerate(kinds):
        if kind in MATRIX_TYPES:
            value = torch.arange(total_matrix * 2, dtype=matrix_dtype)
            value = value.reshape(total_matrix, 2).transpose(0, 1)
        else:
            value = torch.arange(total_tokens * 2 * 3, dtype=head_dtype)
            value = value.reshape(total_tokens, 2, 3).permute(1, 0, 2)
        activations[kind] = value + index * 1000
    return ActivationStore(activations, [0, *accumulate(lengths)])


def _slice_synthetic_store(
    source: ActivationStore,
    start: int,
    end: int,
) -> ActivationStore:
    lengths = [b - a for a, b in zip(source.piece_offsets, source.piece_offsets[1:])]
    matrix_offsets = [0, *accumulate(length * length for length in lengths)]
    activations: dict[ActivationType, Tensor] = {}
    for kind, value in source.activations.items():
        offsets = matrix_offsets if kind in MATRIX_TYPES else source.piece_offsets
        activations[kind] = value[:, offsets[start] : offsets[end]]
    base = source.piece_offsets[start]
    return ActivationStore(
        activations, [offset - base for offset in source.piece_offsets[start : end + 1]]
    )


@pytest.fixture
def mbas_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> StoreEnvironment:
    # Keep ordinary tests independent of the machine's free disk space.
    monkeypatch.setattr(
        "polyprobe.activations.shutil.disk_usage",
        lambda path: SimpleNamespace(free=100 * 1024**3),
    )
    # Only input_ids is used by the store; isolate the test-double cast here.
    pieces = [
        cast(
            DocumentPiece,
            SimpleNamespace(input_ids=torch.zeros((1, length), dtype=torch.long)),
        )
        for length in (2, 3, 1)
    ]
    return pieces, tmp_path


@pytest.mark.parametrize(
    "kinds",
    [
        ("q",),
        ("pattern",),
        ("attn_scores",),
        ("q", "pattern"),
        tuple(sorted(ACTIVATION_TYPES)),
    ],
)
def test_memory_store_synthetic_ragged_round_trip(
    mbas_environment: StoreEnvironment,
    kinds: Sequence[ActivationType],
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store(kinds=kinds)
    example = _slice_synthetic_store(reference, 0, 1)
    with MemoryBackedActivationStore(example, pieces, temp_dir=parent) as store:
        store.write(_slice_synthetic_store(reference, 2, 3), 2, 3)
        store.write(_slice_synthetic_store(reference, 0, 2), 0, 2)
        for start in range(3):
            for end in range(start + 1, 4):
                result = store.read(start, end)
                assert_piece_slice(result, reference, start, end)
                # Exact copying, not merely approximate model agreement.
                expected = _slice_synthetic_store(reference, start, end)
                for kind, tensor in result.activations.items():
                    torch.testing.assert_close(
                        tensor, expected.activations[kind], rtol=0, atol=0
                    )
                del tensor, result
    assert list(parent.iterdir()) == []


@pytest.mark.parametrize(
    "head_dtype, matrix_dtype",
    [
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
        (torch.float32, torch.float64),
    ],
)
def test_memory_store_preserves_dtypes_and_detaches_gradients(
    mbas_environment: StoreEnvironment,
    head_dtype: torch.dtype,
    matrix_dtype: torch.dtype,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store(head_dtype=head_dtype, matrix_dtype=matrix_dtype)
    for value in reference.activations.values():
        value.requires_grad_(True)
    with MemoryBackedActivationStore(reference, pieces, temp_dir=parent) as store:
        store.write(reference, 0, 3)
        result = store.read(0, 3)
        for kind, value in result.activations.items():
            assert value.dtype == reference.activations[kind].dtype
            assert value.device.type == "cpu"
            assert not value.requires_grad
            torch.testing.assert_close(
                value, reference.activations[kind].detach(), rtol=0, atol=0
            )
        del value, result


@pytest.mark.parametrize("operation", ["read", "write"])
def test_memory_store_requires_open_before_enter_and_after_exit(
    mbas_environment: StoreEnvironment,
    operation: StoreOperation,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store()
    store = MemoryBackedActivationStore(reference, pieces, temp_dir=parent)

    def perform() -> None:
        if operation == "read":
            store.read(0, 1)
        else:
            store.write(reference, 0, 3)

    with pytest.raises(RuntimeError, match="not open"):
        perform()
    with store:
        store.write(reference, 0, 3)
    with pytest.raises(RuntimeError, match="not open"):
        perform()
    store._cleanup()
    store._cleanup()
    assert list(parent.iterdir()) == []


def test_memory_store_rejects_reentry_without_closing_outer_store(
    mbas_environment: StoreEnvironment,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store()
    store = MemoryBackedActivationStore(reference, pieces, temp_dir=parent)
    with store as opened:
        assert opened is store
        with pytest.raises(RuntimeError, match="already open"):
            store.__enter__()
        store.write(reference, 0, 3)
        result = store.read(0, 3)
        assert_piece_slice(result, reference, 0, 3)
        del result
    assert list(parent.iterdir()) == []


def test_memory_store_cleans_up_and_propagates_body_exception(
    mbas_environment: StoreEnvironment,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store()
    store = MemoryBackedActivationStore(reference, pieces, temp_dir=parent)
    failure = RuntimeError("body failure")
    with pytest.raises(RuntimeError, match="body failure") as caught:
        with store:
            store.write(reference, 0, 3)
            assert len(list(parent.iterdir())) == 1
            raise failure
    assert caught.value is failure
    assert list(parent.iterdir()) == []
    with pytest.raises(RuntimeError, match="not open"):
        store.read(0, 1)


def test_memory_store_reads_are_views_and_overwrite_is_local(
    mbas_environment: StoreEnvironment,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store()
    with MemoryBackedActivationStore(reference, pieces, temp_dir=parent) as store:
        store.write(reference, 0, 3)
        existing_view = store.read(1, 2)
        replacement = _slice_synthetic_store(reference, 1, 2)
        for kind in replacement.activations:
            replacement.activations[kind] = replacement.activations[kind] + 500
        store.write(replacement, 1, 2)
        for kind, value in existing_view.activations.items():
            torch.testing.assert_close(
                value, replacement.activations[kind], rtol=0, atol=0
            )
        # Changing a returned view must also change subsequent reads.
        existing_view.activations["q"][0, 0, 0] = -123
        again = store.read(1, 2)
        assert again.activations["q"][0, 0, 0].item() == -123
        for start, end in [(0, 1), (2, 3)]:
            neighbor = store.read(start, end)
            assert_piece_slice(neighbor, reference, start, end)
            del neighbor
        # These loop variables also hold references to file-backed tensors.
        del value, again, existing_view


@pytest.mark.parametrize("received_types", [(), ("q",), ("q", "pattern", "v")])
def test_memory_store_write_rejects_activation_type_mismatch(
    mbas_environment: StoreEnvironment,
    received_types: Sequence[ActivationType],
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store()
    invalid = _synthetic_store(kinds=received_types)
    with MemoryBackedActivationStore(reference, pieces, temp_dir=parent) as store:
        with pytest.raises(ValueError, match="Activation types do not match"):
            store.write(invalid, 0, 3)


@pytest.mark.parametrize(
    "kind, bad_shape",
    [
        ("q", (1, 6, 3)),  # wrong head count
        ("q", (2, 5, 3)),  # wrong token count
        ("q", (2, 6, 4)),  # wrong head dimension
        ("q", (2, 18)),  # wrong rank
        ("pattern", (1, 14)),  # wrong head count
        ("pattern", (2, 13)),  # wrong sum of squared lengths
        ("pattern", (2, 6)),  # token count used instead of squared lengths
        ("pattern", (2, 14, 1)),
    ],
)
def test_memory_store_write_rejects_incorrect_tensor_shape(
    mbas_environment: StoreEnvironment,
    kind: ActivationType,
    bad_shape: tuple[int, ...],
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store(kinds=(kind,))
    invalid = _synthetic_store(kinds=(kind,))
    invalid.activations[kind] = torch.zeros(bad_shape)
    with MemoryBackedActivationStore(reference, pieces, temp_dir=parent) as store:
        with pytest.raises(ValueError, match="require shape"):
            store.write(invalid, 0, 3)


@pytest.mark.parametrize("shape", [(2,), (1, 2, 3, 4)])
def test_memory_store_unsupported_rank_cleans_up_on_enter(
    mbas_environment: StoreEnvironment,
    shape: tuple[int, ...],
) -> None:
    pieces, parent = mbas_environment
    reference = ActivationStore({"q": torch.zeros(shape)}, [0, 2])
    store = MemoryBackedActivationStore(reference, pieces, temp_dir=parent)
    with pytest.raises(ValueError, match="unsupported shape"):
        with store:
            pytest.fail("Invalid activation shape should prevent entry")
    assert list(parent.iterdir()) == []
    with pytest.raises(RuntimeError, match="not open"):
        store.read(0, 1)


@pytest.mark.parametrize("free_delta", [-1, 0, 1])
@pytest.mark.parametrize(
    "kinds, dtype",
    [
        (("q",), torch.float16),
        (("pattern",), torch.float64),
        (("q", "pattern"), torch.float32),
    ],
)
def test_memory_store_disk_space_threshold(
    mbas_environment: StoreEnvironment,
    monkeypatch: pytest.MonkeyPatch,
    free_delta: int,
    kinds: Sequence[ActivationType],
    dtype: torch.dtype,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store(kinds=kinds, head_dtype=dtype, matrix_dtype=dtype)
    required = sum(
        value.numel() * value.element_size() for value in reference.activations.values()
    )
    monkeypatch.setattr(
        "polyprobe.activations.shutil.disk_usage",
        lambda path: SimpleNamespace(free=required + 5 * 1024**3 + free_delta),
    )
    store = MemoryBackedActivationStore(reference, pieces, temp_dir=parent)
    if free_delta < 0:
        with pytest.raises(RuntimeError, match="Activation cache requires"):
            with store:
                pytest.fail("Insufficient disk space should prevent entry")
    else:
        with store:
            store.write(reference, 0, 3)
    assert list(parent.iterdir()) == []


def test_memory_store_disk_estimate_accounts_for_mixed_dtypes(
    mbas_environment: StoreEnvironment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store(head_dtype=torch.float32, matrix_dtype=torch.float64)
    required = sum(
        value.numel() * value.element_size() for value in reference.activations.values()
    )
    monkeypatch.setattr(
        "polyprobe.activations.shutil.disk_usage",
        lambda path: SimpleNamespace(free=required + 5 * 1024**3 - 1),
    )
    with pytest.raises(RuntimeError, match="Activation cache requires"):
        with MemoryBackedActivationStore(reference, pieces, temp_dir=parent):
            pass
    assert list(parent.iterdir()) == []


def test_memory_store_mapping_failure_cleans_up_partial_allocation(
    mbas_environment: StoreEnvironment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pieces, parent = mbas_environment
    reference = _synthetic_store()
    original_from_file = torch.from_file
    calls: list[str] = []

    def fail_second_mapping(
        filename: str,
        shared: bool = False,
        size: int = 0,
        *,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        calls.append(filename)
        if len(calls) == 2:
            raise OSError("simulated mapping failure")
        return original_from_file(filename, shared=shared, size=size, dtype=dtype)

    monkeypatch.setattr(torch, "from_file", fail_second_mapping)
    store = MemoryBackedActivationStore(reference, pieces, temp_dir=parent)
    with pytest.raises(OSError, match="simulated mapping failure"):
        with store:
            pytest.fail("Failed mapping should prevent entry")
    assert len(calls) == 2
    assert list(parent.iterdir()) == []
    with pytest.raises(RuntimeError, match="not open"):
        store.read(0, 1)
