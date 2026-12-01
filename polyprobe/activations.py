# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
import shutil
import tempfile
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from types import TracebackType
from typing import Literal, Self, get_args

import torch
from torch import Tensor

from polyprobe.document import DocumentPiece

logger = logging.getLogger(__name__)

ActivationType = Literal["k", "q", "rot_k", "rot_q", "v", "z", "attn_scores", "pattern"]

ACTIVATION_TYPES = frozenset(get_args(ActivationType))


@dataclass
class ActivationStore:
    """
    Captures the relevant activations gathered from heads while a document piece is being encoded by an LM.

    activations: a dictionary from activation types to tensors with shape (heads, tokens, dim) or (heads, attending tokens * attended tokens).
    piece_offsets: the offsets demarcating information about different document pieces in dimension 1 of the tensors in *activations*.
    """

    activations: dict[ActivationType, Tensor]
    piece_offsets: list[int]


class MemoryBackedActivationStore:
    """
    Allows a large amount of activation information to be written to a temporary file directory and mapped into memory as required.
    Used in the training runner where the same activations are required over and over again for train and eval. This object is
    a context manager, e.g.:

    ```
    with MemoryBackedActivationStore(example_activation_store, pieces) as mbas:
        ...
    ```

    Note that reading from this store yields a view on the temporary file which must be deallocated using *del* after use and before
    leaving the context manager, otherwise issues with temporary file management may arise on some platforms.

    example_activation_store: an activation store encoded for typically a single short document piece for reference on which tensors
        the probe requires and what their shapes are.
    pieces: the document pieces whose activations will be written and mapped by this store. Writing and reading must respect the order
        in which they are presented to this __init__() method.
    temp_dir: the path under which to create and use the temporary directory, or *None* to use the operating-system standard.
    """

    def __init__(
        self,
        example_activation_store: ActivationStore,
        pieces: list[DocumentPiece],
        temp_dir: Path | None = None,
    ) -> None:
        if not pieces:
            raise ValueError("pieces must not be empty")

        self._activation_shapes = {
            activation_type: tuple(activation.shape)
            for activation_type, activation in example_activation_store.activations.items()
        }

        head_tensors = [
            act
            for act in example_activation_store.activations.values()
            if len(act.shape) == 3
        ]
        self._head_dtype = head_tensors[0].dtype if head_tensors else None

        matrix_tensors = [
            act
            for act in example_activation_store.activations.values()
            if len(act.shape) == 2
        ]
        self._matrix_dtype = matrix_tensors[0].dtype if matrix_tensors else None

        piece_lengths = [len(piece.input_ids[0]) for piece in pieces]
        squared_piece_lengths = [length * length for length in piece_lengths]

        self._head_boundaries = list(accumulate(piece_lengths, initial=0))
        self._matrix_boundaries = list(accumulate(squared_piece_lengths, initial=0))

        self._temp_parent_dir = temp_dir
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._activations: dict[ActivationType, Tensor] = {}

    def __enter__(self) -> Self:

        if self._temp_dir is not None:
            raise RuntimeError("Activation store is already open")

        self._temp_dir = tempfile.TemporaryDirectory(
            prefix="polyprobe-mbas-",
            dir=self._temp_parent_dir,
        )

        try:
            temp_dir_path = Path(self._temp_dir.name)

            total_tokens = self._head_boundaries[-1]
            total_matrix_elements = self._matrix_boundaries[-1]

            usage = shutil.disk_usage(temp_dir_path)

            required_bytes = 0

            for activation_type, shape in self._activation_shapes.items():
                if len(shape) == 3:
                    num_elements = shape[0] * total_tokens * shape[2]
                    dtype = self._head_dtype
                elif len(shape) == 2:
                    num_elements = shape[0] * total_matrix_elements
                    dtype = self._matrix_dtype
                else:
                    raise ValueError(
                        f"Activation {activation_type!r} has unsupported shape "
                        f"{shape}; expected 2D or 3D"
                    )

                element_size = torch.empty(0, dtype=dtype).element_size()
                required_bytes += num_elements * element_size

            safety_margin = 5 * 1024**3

            if required_bytes + safety_margin > usage.free:
                raise RuntimeError(
                    f"Activation cache requires approximately "
                    f"{required_bytes / 1024**3:.1f} GiB, but only "
                    f"{usage.free / 1024**3:.1f} GiB is free in {self._temp_dir.name}"
                )

            for activation_type, shape in self._activation_shapes.items():
                path = temp_dir_path / f"{activation_type}.bin"

                if len(shape) == 3:
                    num_heads, _, dimension = shape

                    storage = torch.from_file(
                        str(path),
                        shared=True,
                        size=num_heads * total_tokens * dimension,
                        dtype=self._head_dtype,
                    )

                    self._activations[activation_type] = storage.view(
                        total_tokens,
                        num_heads,
                        dimension,
                    )

                elif len(shape) == 2:
                    num_heads, _ = shape

                    storage = torch.from_file(
                        str(path),
                        shared=True,
                        size=num_heads * total_matrix_elements,
                        dtype=self._matrix_dtype,
                    )

                    self._activations[activation_type] = storage.view(
                        total_matrix_elements,
                        num_heads,
                    )

                else:
                    raise ValueError(
                        f"Activation {activation_type!r} has unsupported shape "
                        f"{shape}; expected 2D or 3D"
                    )

            return self
        except BaseException:
            self._cleanup()
            raise

    def write(
        self,
        activation_store: ActivationStore,
        start_piece_idx: int,
        end_piece_idx: int,
    ) -> None:
        """Writes an *ActivationStore* to the specified position on disk.

        activation_store: the in-memory activation store.
        start_piece_idx, end_piece_idx: the indices of the pieces for which to store the activations.
        """
        self._require_open()
        self._validate_piece_range(start_piece_idx, end_piece_idx)
        expected_types = set(self._activations)
        received_types = set(activation_store.activations)

        if received_types != expected_types:
            raise ValueError(
                f"Activation types do not match; "
                f"received={sorted(received_types)}, expected={sorted(expected_types)}"
            )

        for activation_type, source in activation_store.activations.items():
            try:
                destination = self._activations[activation_type]
            except KeyError as error:
                raise KeyError(
                    f"No file-backed storage was allocated for " f"{activation_type!r}"
                ) from error

            source = source.detach()

            if destination.ndim == 3:
                start_offset = self._head_boundaries[start_piece_idx]
                end_offset = self._head_boundaries[end_piece_idx]

                expected_shape: tuple[int, ...] = (
                    destination.shape[1],
                    end_offset - start_offset,
                    destination.shape[2],
                )

                if tuple(source.shape) != expected_shape:
                    raise ValueError(
                        f"For activation {activation_type!r}, pieces "
                        f"[{start_piece_idx}, {end_piece_idx}] require shape "
                        f"{expected_shape}, but received {tuple(source.shape)}"
                    )

                destination[
                    start_offset:end_offset,
                    :,
                    :,
                ].copy_(source.permute(1, 0, 2))

            elif destination.ndim == 2:
                start_offset = self._matrix_boundaries[start_piece_idx]
                end_offset = self._matrix_boundaries[end_piece_idx]

                expected_shape = (
                    destination.shape[1],
                    end_offset - start_offset,
                )

                if tuple(source.shape) != expected_shape:
                    raise ValueError(
                        f"For activation {activation_type!r}, pieces "
                        f"[{start_piece_idx}, {end_piece_idx}] require shape "
                        f"{expected_shape}, but received {tuple(source.shape)}"
                    )

                destination[
                    start_offset:end_offset,
                    :,
                ].copy_(source.permute(1, 0))

            else:
                raise AssertionError("Stored activation must be 2D or 3D")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        self._cleanup()
        # Do not suppress exceptions raised inside the with block.
        return False

    def read(
        self,
        start_piece_idx: int,
        end_piece_idx: int,
    ) -> ActivationStore:
        """Returns a view over the specified activation tensors, packages as an *ActivationStore* object.

        start_piece_idx, end_piece_idx: the indices of the pieces for which to return the activations.
        """
        self._require_open()
        self._validate_piece_range(start_piece_idx, end_piece_idx)

        return_activations: dict[ActivationType, Tensor] = {}

        for activation_type, activation in self._activations.items():
            if activation.ndim == 3:
                start_offset = self._head_boundaries[start_piece_idx]
                end_offset = self._head_boundaries[end_piece_idx]

                return_activations[activation_type] = activation[
                    start_offset:end_offset,
                    :,
                    :,
                ].permute(1, 0, 2)

            elif activation.ndim == 2:
                start_offset = self._matrix_boundaries[start_piece_idx]
                end_offset = self._matrix_boundaries[end_piece_idx]

                return_activations[activation_type] = activation[
                    start_offset:end_offset,
                    :,
                ].permute(1, 0)

            else:
                raise AssertionError("Stored activation must be 2D or 3D")

        chunk_start = self._head_boundaries[start_piece_idx]

        piece_offsets = [
            offset - chunk_start
            for offset in self._head_boundaries[start_piece_idx : end_piece_idx + 1]
        ]

        return ActivationStore(
            activations=return_activations,
            piece_offsets=piece_offsets,
        )

    def _validate_piece_range(
        self,
        start_piece_idx: int,
        end_piece_idx: int,
    ) -> None:
        num_pieces = len(self._head_boundaries) - 1
        if not (0 <= start_piece_idx < end_piece_idx <= num_pieces):
            raise IndexError(
                "Expected a non-empty half-open piece range satisfying "
                f"0 <= start < end <= {num_pieces}, but got "
                f"[{start_piece_idx}, {end_piece_idx})"
            )

    def _require_open(self) -> None:
        if self._temp_dir is None:
            raise RuntimeError(
                "MemoryBackedActivationStore is not open; "
                "use it inside a with statement"
            )

    def _cleanup(self) -> None:
        # Remove this class's references to the mappings before attempting to
        # delete their backing files.
        self._activations.clear()

        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
