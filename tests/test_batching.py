# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from typing import cast
from unittest.mock import Mock

import pytest
import torch

from polyprobe.batching import BatchingMemoryException, BatchSizeManager


@pytest.mark.parametrize(
    "first_shape, dims_to_reduce, device_name, error",
    # no cpu tests as the process may be killed by the OS
    [
        ([50, 50, 5000000000], [2], "cuda", False),
        ([50, 50, 5000000000], [2], "mps", False),
        ([50, 50, 500000000000], [0, 1], "cuda", True),
        ([50, 50, 500000000000], [0, 1], "mps", True),
        ([500000, 5000000, 500000], [0, 2], "cuda", False),
        ([500000, 5000000, 500000], [0, 2], "mps", False),
    ],
)
def test_batch_size_manager(
    first_shape: list[int], dims_to_reduce: list[int], device_name: str, error: bool
) -> None:
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if device_name == "mps" and not torch.mps.is_available():
        pytest.skip("MPS is not available")

    device = torch.device(device_name)

    def loop_attempts(shape: list[int]) -> list[int] | None:
        while True:
            try:
                with batch_size_manager.batch_size_to_attempt(
                    shape
                ) as attempted_batch_size:
                    torch.zeros(attempted_batch_size, device=device)
                    return attempted_batch_size
            except BatchingMemoryException:
                continue
            except ValueError as e:
                assert error
                assert "cannot be reduced further" in str(e)
                for dim in range(len(shape)):
                    if dim in dims_to_reduce:
                        assert attempted_batch_size[dim] == 1
                return None

    batch_size_manager = BatchSizeManager(
        dims_to_reduce, ["1", "2", "3"], device, "testing", reduce_factor=0.1
    )
    batch_size = loop_attempts(first_shape)
    if not batch_size:
        return
    assert not error
    for dim in range(len(first_shape)):
        if dim in dims_to_reduce:
            assert batch_size[dim] < first_shape[dim]
        else:
            assert batch_size[dim] == first_shape[dim]
    doubled_full_shape = batch_size[:]
    for dim in range(len(doubled_full_shape)):
        if dim not in dims_to_reduce:
            doubled_full_shape[dim] *= 5
    doubled_batch_size = loop_attempts(doubled_full_shape)
    for dim in range(len(first_shape)):
        if dim in dims_to_reduce:
            assert cast(list[int], doubled_batch_size)[dim] <= batch_size[dim]


def _ignore_empty_cache(device: torch.device) -> None:
    pass


def _is_not_oom(error: RuntimeError) -> bool:
    return False


def _make_batch_size_manager(monkeypatch: pytest.MonkeyPatch) -> BatchSizeManager:
    """Keep unit tests independent of accelerator hardware and cache state."""
    monkeypatch.setattr("polyprobe.batching.empty_cache", _ignore_empty_cache)
    return BatchSizeManager(
        [1, 0],
        ["rows", "columns", "features"],
        torch.device("cpu"),
        "unit test",
        reduce_factor=0.5,
    )


@pytest.mark.parametrize(
    "dims, labels, message",
    [
        ([0, 0], ["rows"], "duplicate"),
        ([0], ["rows", "rows"], "duplicate"),
        ([1], ["rows"], "dim_labels contains only"),
    ],
)
def test_rejects_invalid_dimensions(
    dims: list[int], labels: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        BatchSizeManager(dims, labels, torch.device("cpu"), "test")


@pytest.mark.parametrize("factor", [-1.0, 0.0, 1.0, 2.0])
def test_rejects_invalid_reduce_factor(factor: float) -> None:
    with pytest.raises(ValueError, match="reduce_factor"):
        BatchSizeManager(
            [0], ["rows"], torch.device("cpu"), "test", reduce_factor=factor
        )


def test_success_preserves_full_shape_and_failure_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    shape = [8, 4, 3]
    for _ in range(2):
        with batch_size_manager.batch_size_to_attempt(shape) as batch:
            assert batch == shape
            assert batch is not shape
    assert batch_size_manager.batch_shape == shape
    assert batch_size_manager.batch_shape is not shape
    assert shape == [8, 4, 3]
    assert batch_size_manager.has_failed is False


def test_rejects_full_shape_missing_reducible_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    with pytest.raises(ValueError, match="more dimensions than full shape"):
        with batch_size_manager.batch_size_to_attempt([8]):
            pytest.fail("Invalid shape must be rejected before entering the body")
    assert batch_size_manager.batch_shape is None


def test_reduces_dimensions_in_requested_order(monkeypatch: pytest.MonkeyPatch) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    shape = [4, 4, 3]
    # Dimension 1 reaches one before dimension 0 is reduced; dimension 2 is fixed.
    for expected in ([4, 4, 3], [4, 2, 3], [4, 1, 3], [2, 1, 3]):
        with pytest.raises(BatchingMemoryException):
            with batch_size_manager.batch_size_to_attempt(shape) as batch:
                assert batch == expected
                raise torch.OutOfMemoryError("simulated OOM")
        assert batch_size_manager.has_failed is True
        assert shape == [4, 4, 3]
    with batch_size_manager.batch_size_to_attempt(shape) as batch:
        assert batch == [1, 1, 3]


@pytest.mark.parametrize("factor, expected", [(0.01, 1), (0.5, 1), (0.95, 2)])
def test_reduction_rounds_down_and_never_returns_zero(
    monkeypatch: pytest.MonkeyPatch,
    factor: float,
    expected: int,
) -> None:
    monkeypatch.setattr("polyprobe.batching.empty_cache", _ignore_empty_cache)
    batch_size_manager = BatchSizeManager(
        [0], ["rows"], torch.device("cpu"), "test", reduce_factor=factor
    )
    with pytest.raises(BatchingMemoryException):
        with batch_size_manager.batch_size_to_attempt([3]):
            raise torch.OutOfMemoryError("simulated OOM")
    with batch_size_manager.batch_size_to_attempt([3]) as batch:
        assert batch == [expected]


def test_remembers_limits_but_allows_smaller_inputs_and_changed_fixed_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    with pytest.raises(BatchingMemoryException):
        with batch_size_manager.batch_size_to_attempt([8, 8, 3]):
            raise torch.OutOfMemoryError("simulated OOM")
    for shape, expected in (
        ([16, 16, 9], [8, 4, 9]),
        ([2, 2, 1], [2, 2, 1]),
        ([16, 16, 9], [8, 4, 9]),
    ):
        with batch_size_manager.batch_size_to_attempt(shape) as batch:
            assert batch == expected
    assert batch_size_manager.has_failed is True


def test_exhausted_reducible_dimensions_raise_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    with pytest.raises(ValueError, match="cannot be reduced further"):
        with batch_size_manager.batch_size_to_attempt([1, 1, 9]):
            raise torch.OutOfMemoryError("simulated OOM")
    assert batch_size_manager.batch_shape == [1, 1, 9]
    assert batch_size_manager.has_failed is True


def test_oom_clears_cache_for_configured_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    clear_cache = Mock()
    monkeypatch.setattr("polyprobe.batching.empty_cache", clear_cache)
    with pytest.raises(BatchingMemoryException) as caught:
        with batch_size_manager.batch_size_to_attempt([8, 4, 3]):
            raise torch.OutOfMemoryError("simulated OOM")
    clear_cache.assert_called_once_with(batch_size_manager.device)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True


def test_runtime_oom_is_classified_and_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    error = RuntimeError("backend allocation failed")
    classify = Mock(return_value=True)
    monkeypatch.setattr("polyprobe.batching.is_out_of_memory_error", classify)
    with pytest.raises(BatchingMemoryException):
        with batch_size_manager.batch_size_to_attempt([8, 4, 3]):
            raise error
    classify.assert_called_once_with(error)
    with batch_size_manager.batch_size_to_attempt([8, 4, 3]) as batch:
        assert batch == [8, 2, 3]


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError, TypeError])
def test_unrelated_errors_propagate_without_reducing_or_clearing_cache(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    batch_size_manager = _make_batch_size_manager(monkeypatch)
    clear_cache = Mock()
    monkeypatch.setattr("polyprobe.batching.empty_cache", clear_cache)
    monkeypatch.setattr("polyprobe.batching.is_out_of_memory_error", _is_not_oom)
    error = error_type("unrelated failure")
    with pytest.raises(error_type) as caught:
        with batch_size_manager.batch_size_to_attempt([8, 4, 3]):
            raise error
    assert caught.value is error
    assert batch_size_manager.batch_shape == [8, 4, 3]
    assert batch_size_manager.has_failed is False
    clear_cache.assert_not_called()
