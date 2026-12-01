# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import cast

import torch

from polyprobe.util import empty_cache, is_out_of_memory_error

logger = logging.getLogger(__name__)


class BatchingMemoryException(Exception):
    pass


class BatchSizeManager:
    """Attempts different batch sizes across n dimensions, gradually reducing each dimension in the specified order
    until a batch size is found that fits in the available memory.

    Consecutive calls to batch_size_to_attempt() retain information about the maximum batch size derived from previous
        failed attempts, in order that e.g. the same batch size manager may be used to train multiple labels without having
        to derive the correct batch size for each one. To reset the learned dimension sizes, instantiate a new batch size
        manager.

    dims_to_reduce: the dimensions to reduce in the order to try, e.g. [1, 0]
    dim_labels: labels for all dimensions, including non-reducible dimensions, at least up to the highest value in *dims_to_reduce*,
        ordered by their indices rather than by *dims_to_reduce*.
    caller_label: a label specifying what the manager is being used for, e.g. 'evaluation'.
    reduce_factor: the decimal by which the batch size in a dimension is multiplied after an OOM.
    """

    def __init__(
        self,
        dims_to_reduce: list[int],
        dim_labels: list[str],
        device: torch.device,
        caller_label: str,
        *,
        reduce_factor: float = 0.95,
    ):
        if len(set(dims_to_reduce)) != len(dims_to_reduce):
            raise ValueError(
                f"Dims_to_reduce {dims_to_reduce} may not contain duplicate values."
            )
        if len(set(dim_labels)) != len(dim_labels):
            raise ValueError(
                f"Dim_labels {dim_labels} may not contain duplicate values."
            )

        if max(dims_to_reduce) >= len(dim_labels):
            raise ValueError(
                f"Dims_to_reduce specifies at least {max(dims_to_reduce)} dimension(s); dim_labels contains only {len(dim_labels)} value(s)."
            )
        self.dims_to_reduce = dims_to_reduce[:]
        self.dim_labels = dim_labels[:]
        self.device = device
        self.caller_label = caller_label
        self.batch_shape: list[int] | None = None
        if reduce_factor <= 0.0 or reduce_factor >= 1.0:
            raise ValueError("reduce_factor must be a float value 0<x<1.")
        self.reduce_factor = reduce_factor
        self.has_failed = False

    def _notify_failure(self, e: Exception) -> None:
        e.__traceback__ = None
        del e
        empty_cache(self.device)
        self.has_failed = True
        batch_shape = cast(list[int], self.batch_shape)
        original_batch_shape = batch_shape[:]
        for dim_to_reduce in self.dims_to_reduce:
            if batch_shape[dim_to_reduce] == 1:
                continue
            potential_dim_size = int(batch_shape[dim_to_reduce] * self.reduce_factor)
            batch_shape[dim_to_reduce] = max(1, potential_dim_size)
            break
        else:
            raise ValueError(
                f"The batch shape {original_batch_shape} has caused an OOM and cannot be reduced further."
            )
        logger.info(
            f"An OOM occurred for {self.caller_label} with batch size {self._get_repr(original_batch_shape)}, reducing batch size to {self._get_repr(batch_shape)}."
        )

    @contextmanager
    def batch_size_to_attempt(
        self, full_shape: list[int]
    ) -> Generator[list[int], None, None]:
        """Called with the shape of the data to process; yields the batch size to attempt,
        which is progressively reduced following OOMs until the data fits.

        As long as batching is being attempted for the same data, the value of *full_shape*
        should remain the same.
        """
        if any(d >= len(full_shape) for d in self.dims_to_reduce):
            raise ValueError(
                f"Dims to reduce {self.dims_to_reduce} specify more dimensions than full shape {full_shape}."
            )
        shape_to_return = full_shape[:]
        if not self.batch_shape:
            self.batch_shape = full_shape[:]
            logger.info(
                f"Initial batch shape for {self.caller_label} is {self._get_repr(self.batch_shape)}."
            )
        else:
            for dim in range(len(shape_to_return)):
                if (
                    dim in self.dims_to_reduce
                    and self.batch_shape[dim] < shape_to_return[dim]
                ):
                    shape_to_return[dim] = self.batch_shape[dim]
        try:
            yield shape_to_return
        except torch.OutOfMemoryError as e:
            self._notify_failure(e)
            raise BatchingMemoryException() from None
        except RuntimeError as e:
            if is_out_of_memory_error(e):
                self._notify_failure(e)
                raise BatchingMemoryException() from None
            raise

    def _get_repr(self, batch_shape: list[int]) -> str:
        batch_repr = ", ".join(
            f"{dim} {self.dim_labels[idx]}" for idx, dim in enumerate(batch_shape)
        )

        return f"({batch_repr})" if len(batch_shape) > 1 else batch_repr
