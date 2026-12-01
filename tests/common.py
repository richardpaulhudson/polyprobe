# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Callable
from itertools import accumulate
from typing import TypeAlias

import torch

from polyprobe.activations import ActivationStore, ActivationType
from polyprobe.document import DocumentPiece, DocumentPieceList
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import PolyprobeLabelEvaluation

MATRIX_TYPES: tuple[ActivationType, ...] = ("attn_scores", "pattern")


def assert_piece_slice(
    actual: ActivationStore,
    source: ActivationStore,
    start: int,
    end: int,
) -> None:
    token_offsets = source.piece_offsets
    lengths = [b - a for a, b in zip(token_offsets, token_offsets[1:])]
    matrix_offsets = [0, *accumulate(length * length for length in lengths)]
    assert actual.piece_offsets == [
        offset - token_offsets[start] for offset in token_offsets[start : end + 1]
    ]
    assert set(actual.activations) == set(source.activations)
    for kind, expected in source.activations.items():
        offsets = matrix_offsets if kind in MATRIX_TYPES else token_offsets
        expected = expected[:, offsets[start] : offsets[end]]
        torch.testing.assert_close(
            actual.activations[kind], expected, rtol=1e-3, atol=1e-3
        )


def document_piece_list(text: str, lm_encoder: LMEncoder) -> DocumentPieceList:
    pieces: list[DocumentPiece] = []
    start = 0
    for match in re.finditer(r"\.", text):
        end = match.end()
        pieces.append(
            lm_encoder.create_document_piece(text[start:end], f"{start}—{end}")
        )
        start = end
    return DocumentPieceList(
        pieces=pieces,
        lm_name=lm_encoder.lm_name,
    )


SyntheticEvaluationFactory: TypeAlias = Callable[[], PolyprobeLabelEvaluation]


def make_evaluation() -> PolyprobeLabelEvaluation:
    return PolyprobeLabelEvaluation(
        num_index_tuples=100,
        num_positive_index_tuples=20,
        best_f1=0.5,
        precision_at_best_f1=0.5,
        recall_at_best_f1=0.5,
        best_f1_rank_fraction=0.2,
        roc_auc=0.8123,
        normalized_median_positive_rank_score=0.75,
        average_precision=0.625,
        threshold_at_best_f1=1.5,
        threshold_by_recall_percent={50: 1.5, 100: -1.0},
        rank_fraction_by_recall_percent={50: 0.2, 100: 0.8},
        precision_by_recall_percent={50: 0.5, 100: 0.25},
    )
