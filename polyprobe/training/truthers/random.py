# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import logging

import torch
from torch import Tensor

from polyprobe.document import DocumentPiece, TrainingLabel

from .truther import Truther

logger = logging.getLogger(__name__)


class RandomTruther(Truther):
    """
    The random truther is used for experimental controls. However many positive training labels
    there are in the genuine training data, a corresponding number of index tuples are sampled randomly
    and marked as true. This generates a baseline corresponding to *LastToLastTruther*. The seed,
    piece text, and identifier determine a repeatable permutation for a fixed candidate list on the
    same backend.  Note that a significant selection effect remains
    (see https://github.com/richardpaulhudson/polyprobe#13-methodological-notes).
    """

    def __init__(self, seed: int = 4711) -> None:
        super().__init__()
        self.seed = seed

    def get_truths_impl(
        self,
        piece: DocumentPiece,
        index_tuples: Tensor,
        training_labels: list[TrainingLabel],
        candidate_to_row: dict[tuple[int, ...], int],
    ) -> tuple[Tensor, Tensor]:
        truths = torch.zeros(
            index_tuples.shape[0], dtype=torch.bool, device=index_tuples.device
        )

        n_truths = len(training_labels)
        if n_truths > index_tuples.shape[0]:
            raise ValueError(
                f"There are {n_truths} training labels, but only "
                f"{index_tuples.shape[0]} candidate index tuples."
            )

        seed_material = f"{self.seed}:{piece.text}:{piece.identifier}".encode("utf-8")
        digest = hashlib.blake2b(seed_material, digest_size=8).digest()
        seed = int.from_bytes(digest, "big")
        generator = torch.Generator(device=index_tuples.device).manual_seed(seed)
        random_rows = torch.randperm(
            index_tuples.shape[0], device=index_tuples.device, generator=generator
        )[:n_truths]

        truths[random_rows] = True

        return truths, index_tuples

    def check_label_and_order(self, label: str, order: tuple[int, ...]) -> None:
        pass
