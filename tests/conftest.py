# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
import torch
from common import SyntheticEvaluationFactory, make_evaluation
from torch import Tensor, tensor

from polyprobe.activations import (
    ACTIVATION_TYPES,
    ActivationStore,
    ActivationType,
    MemoryBackedActivationStore,
)
from polyprobe.config import RunConfig
from polyprobe.document import (
    DocumentPiece,
    DocumentPieceList,
    MatchedTrainingToken,
    TrainingLabel,
)
from polyprobe.evaluation import LabelEvaluator
from polyprobe.inferrer import PolyprobeInferrer
from polyprobe.manager import PolyprobeManager
from polyprobe.model import (
    PolyprobeLabelEvaluation,
    PolyprobeLabelModel,
    PolyprobeModel,
)
from polyprobe.registry import PolyprobeRegistry
from polyprobe.util import get_device


@pytest.fixture(scope="session")
def manager() -> PolyprobeManager:
    return PolyprobeManager("Qwen/Qwen3-4B")


@pytest.fixture(scope="session")
def pieces(manager: PolyprobeManager) -> list[DocumentPiece]:
    # Explicit pieces avoid the original regex helper dropping trailing text.
    return [
        manager.lm_encoder.create_document_piece(text, str(index))
        for index, text in enumerate(
            [
                "Hi.",
                "A deliberately longer sentence with several different words.",
                "Yes.",
            ]
        )
    ]


@pytest.fixture(scope="session")
def german_switched() -> DocumentPieceList:
    return DocumentPieceList(
        pieces=[
            DocumentPiece(
                text="Das Haus sah die Frau.",
                input_ids=tensor([[32617, 47375, 822, 71, 2746, 51743, 13]]),
                lm_offsets=[
                    (0, 3),
                    (3, 8),
                    (8, 11),
                    (11, 12),
                    (12, 16),
                    (16, 21),
                    (21, 22),
                ],
                identifier="german switched (0, 22)",
                training_tokens={
                    0: MatchedTrainingToken(
                        idx=0, training_offsets=(0, 3), matching_lm_token_idxs=[0]
                    ),
                    1: MatchedTrainingToken(
                        idx=1, training_offsets=(4, 8), matching_lm_token_idxs=[1]
                    ),
                    2: MatchedTrainingToken(
                        idx=2, training_offsets=(9, 12), matching_lm_token_idxs=[2, 3]
                    ),
                    3: MatchedTrainingToken(
                        idx=3, training_offsets=(13, 16), matching_lm_token_idxs=[4]
                    ),
                    4: MatchedTrainingToken(
                        idx=4, training_offsets=(17, 21), matching_lm_token_idxs=[5]
                    ),
                    5: MatchedTrainingToken(
                        idx=5, training_offsets=(21, 22), matching_lm_token_idxs=[6]
                    ),
                },
                training_labels={
                    TrainingLabel(name="obj", training_token_idxs=(1, 2), order=(0, 1)),
                    TrainingLabel(
                        name="nsubj", training_token_idxs=(2, 4), order=(1, 0)
                    ),
                },
            ),
            DocumentPiece(
                text="Die Frau sah das Haus.",
                input_ids=tensor([[18175, 51743, 822, 71, 6616, 47375, 13]]),
                lm_offsets=[
                    (0, 3),
                    (3, 8),
                    (8, 11),
                    (11, 12),
                    (12, 16),
                    (16, 21),
                    (21, 22),
                ],
                identifier="(23, 45)",
                training_tokens={
                    0: MatchedTrainingToken(
                        idx=0, training_offsets=(0, 3), matching_lm_token_idxs=[0]
                    ),
                    1: MatchedTrainingToken(
                        idx=1, training_offsets=(4, 8), matching_lm_token_idxs=[1]
                    ),
                    2: MatchedTrainingToken(
                        idx=2, training_offsets=(9, 12), matching_lm_token_idxs=[2, 3]
                    ),
                    3: MatchedTrainingToken(
                        idx=3, training_offsets=(13, 16), matching_lm_token_idxs=[4]
                    ),
                    4: MatchedTrainingToken(
                        idx=4, training_offsets=(17, 21), matching_lm_token_idxs=[5]
                    ),
                    5: MatchedTrainingToken(
                        idx=5, training_offsets=(21, 22), matching_lm_token_idxs=[6]
                    ),
                },
                training_labels={
                    TrainingLabel(
                        name="nsubj", training_token_idxs=(1, 2), order=(0, 1)
                    ),
                    TrainingLabel(name="obj", training_token_idxs=(2, 4), order=(1, 0)),
                },
            ),
        ],
        lm_name="Qwen/Qwen3-4B",
        assigned_training_labels_and_orders={
            ("nsubj", (0, 1)),
            ("obj", (0, 1)),
            ("nsubj", (1, 0)),
            ("obj", (1, 0)),
        },
    )


@pytest.fixture(scope="session")
def english_nonsense() -> DocumentPieceList:
    return DocumentPieceList(
        pieces=[
            DocumentPiece(
                text="The brewrif surprissed the fwoefinwo",
                input_ids=tensor(
                    [
                        [
                            785,
                            16695,
                            92266,
                            6218,
                            1038,
                            291,
                            279,
                            282,
                            1126,
                            823,
                            258,
                            1126,
                        ]
                    ]
                ),
                lm_offsets=[
                    (0, 3),
                    (3, 8),
                    (8, 11),
                    (11, 17),
                    (17, 20),
                    (20, 22),
                    (22, 26),
                    (26, 28),
                    (28, 30),
                    (30, 32),
                    (32, 34),
                    (34, 36),
                ],
                identifier="0—36",
                training_tokens={
                    0: MatchedTrainingToken(
                        idx=0, training_offsets=(0, 3), matching_lm_token_idxs=[0]
                    ),
                    1: MatchedTrainingToken(
                        idx=1, training_offsets=(4, 11), matching_lm_token_idxs=[1, 2]
                    ),
                    2: MatchedTrainingToken(
                        idx=2,
                        training_offsets=(12, 22),
                        matching_lm_token_idxs=[3, 4, 5],
                    ),
                    3: MatchedTrainingToken(
                        idx=3, training_offsets=(23, 26), matching_lm_token_idxs=[6]
                    ),
                    4: MatchedTrainingToken(
                        idx=4,
                        training_offsets=(27, 36),
                        matching_lm_token_idxs=[7, 8, 9, 10, 11],
                    ),
                },
                training_labels={
                    TrainingLabel(name="det", training_token_idxs=(0, 1), order=(0, 1)),
                    TrainingLabel(
                        name="nsubj", training_token_idxs=(1, 2), order=(0, 1)
                    ),
                    TrainingLabel(name="det", training_token_idxs=(3, 4), order=(0, 1)),
                    TrainingLabel(name="obj", training_token_idxs=(2, 4), order=(1, 0)),
                },
            )
        ],
        lm_name="Qwen/Qwen3-4B",
        assigned_training_labels_and_orders={
            ("nsubj", (0, 1)),
            ("det", (0, 1)),
            ("obj", (1, 0)),
        },
    )


@pytest.fixture
def label_evaluation() -> PolyprobeLabelEvaluation:
    return PolyprobeLabelEvaluation(
        num_positive_index_tuples=11,
        num_index_tuples=1000,
        best_f1=1.0,
        precision_at_best_f1=1.0,
        recall_at_best_f1=1.0,
        best_f1_rank_fraction=0.011,
        roc_auc=1.0,
        average_precision=1.0,
        normalized_median_positive_rank_score=1.0,
        threshold_at_best_f1=41.399505615234375,
        threshold_by_recall_percent={
            percent: 41.399505615234375 for percent in range(5, 101, 5)
        },
        rank_fraction_by_recall_percent={
            percent: 0.011 for percent in range(5, 101, 5)
        },
        precision_by_recall_percent={percent: 1.0 for percent in range(5, 101, 5)},
        head_nums=[221],
    )


@pytest.fixture(scope="session")
def registry() -> PolyprobeRegistry:
    return PolyprobeRegistry()


@pytest.fixture(scope="session")
def device() -> torch.device:
    return get_device()


def _nsubj_targets(
    documents: DocumentPieceList,
    registry: PolyprobeRegistry,
) -> tuple[list[Tensor], list[Tensor]]:
    truther = registry.get_truther_type("LastToLastTruther")(neutralize=True)  # type: ignore[call-arg]
    selector = registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )()
    index_tuples_list: list[Tensor] = []
    truths_list: list[Tensor] = []
    for piece in documents.pieces:
        index_tuples = selector.get_index_tuples(piece, 2)
        truths, index_tuples = truther.get_truths(
            piece, index_tuples, piece.get_training_labels("nsubj", (0, 1))
        )
        index_tuples_list.append(index_tuples)
        truths_list.append(truths)
    return index_tuples_list, truths_list


@pytest.fixture(scope="session")
def repeated_english_nonsense(
    english_nonsense: DocumentPieceList,
) -> DocumentPieceList:
    # Retain the original ten-piece case: it exercises piece batching and ties.
    return DocumentPieceList(english_nonsense.pieces * 10, english_nonsense.lm_name)


@pytest.fixture(scope="session")
def single_nsubj_targets(
    english_nonsense: DocumentPieceList,
    registry: PolyprobeRegistry,
) -> tuple[list[Tensor], list[Tensor]]:
    return _nsubj_targets(english_nonsense, registry)


@pytest.fixture(scope="session")
def repeated_nsubj_targets(
    repeated_english_nonsense: DocumentPieceList,
    registry: PolyprobeRegistry,
) -> tuple[list[Tensor], list[Tensor]]:
    return _nsubj_targets(repeated_english_nonsense, registry)


@pytest.fixture(scope="session")
def english_nonsense_activations(
    manager: PolyprobeManager,
    english_nonsense: DocumentPieceList,
) -> ActivationStore:
    return manager.lm_encoder.encode(english_nonsense.pieces[:1], {"k", "q"}, 7, None)


@pytest.fixture(scope="session")
def planted_probe_weights(english_nonsense_activations: ActivationStore) -> Tensor:
    keys = english_nonsense_activations.activations["k"]
    queries = english_nonsense_activations.activations["q"]
    key_dim = keys.shape[2]
    query_dim = queries.shape[2]
    weights = torch.zeros([3, key_dim + query_dim + 1], dtype=torch.float32)

    # Head 221 matches a labelled nsubj pair.
    weights[0, :key_dim] = keys[221, 2]
    weights[0, key_dim : key_dim + query_dim] = queries[221, 5]

    # Head 222 matches a pair that is not labelled nsubj.
    weights[1, :key_dim] = keys[222, 5]
    weights[1, key_dim : key_dim + query_dim] = queries[222, 11]

    # Head 223 is the original deterministic distractor; all biases remain zero.
    generator = torch.Generator().manual_seed(4711)
    weights[2, : key_dim + query_dim] = torch.rand(
        key_dim + query_dim, generator=generator
    )
    return weights


@pytest.fixture(scope="session")
def label_evaluator(
    registry: PolyprobeRegistry,
    manager: PolyprobeManager,
    device: torch.device,
) -> LabelEvaluator:
    run_config = RunConfig(
        initial_document_encoding_batch_size=100,
        specified_maximum_tensor_mebibytes=10000000,
        log_recall_percent_stats=True,
        log_diagnostic_examples=True,
        num_diagnostic_examples_per_group=2,
    )
    return LabelEvaluator(
        registry,
        manager.lm_encoder,
        run_config,
        "LinearProbe",
        {},
        ["LeftKProbeComponent", "RightQProbeComponent"],
        10000000,
        device,
    )


@pytest.fixture(scope="session")
def head_evaluations(
    manager: PolyprobeManager,
    label_evaluator: LabelEvaluator,
    repeated_english_nonsense: DocumentPieceList,
    repeated_nsubj_targets: tuple[list[Tensor], list[Tensor]],
    planted_probe_weights: Tensor,
) -> list[PolyprobeLabelEvaluation]:
    index_tuples_list, truths_list = repeated_nsubj_targets
    pieces = repeated_english_nonsense.pieces
    activation_store = manager.lm_encoder.encode(pieces, {"k", "q"}, 7, None)
    # Consume the store inside its context; only the resulting metrics escape.
    with MemoryBackedActivationStore(activation_store, pieces) as mbas:
        mbas.write(activation_store, 0, len(pieces))
        return label_evaluator.evaluate_heads(
            221,
            planted_probe_weights,
            mbas,
            0,
            len(pieces),
            index_tuples_list,
            truths_list,
            [5, 100],
            False,
        )


@pytest.fixture(scope="session")
def passthrough_label_model(planted_probe_weights: Tensor) -> PolyprobeLabelModel:
    return PolyprobeLabelModel(
        "nsubj",
        (0, 1),
        "LinearProbe",
        {},
        ["LeftKProbeComponent", "RightQProbeComponent"],
        "PassthroughPooler",
        {},
        "CausalCombinatorialIndexTupleSelector",
        {},
        "AveragePrecisionScorer",
        {},
        "LastToLastTruther",
        {"neutralize": True},
        [221],
        planted_probe_weights[:1].clone(),
        set(),
        None,  # type: ignore[arg-type]
        num_head_results_to_pool=1,
    )


@pytest.fixture(scope="session")
def mean_label_model(planted_probe_weights: Tensor) -> PolyprobeLabelModel:
    return PolyprobeLabelModel(
        "nsubj",
        (0, 1),
        "LinearProbe",
        {},
        ["LeftKProbeComponent", "RightQProbeComponent"],
        "MeanPooler",
        {},
        "CausalCombinatorialIndexTupleSelector",
        {},
        "AveragePrecisionScorer",
        {},
        "LastToLastTruther",
        {"neutralize": True},
        [221, 222],
        planted_probe_weights[:2].clone(),
        set(),
        None,  # type: ignore[arg-type]
        num_head_results_to_pool=2,
    )


@pytest.fixture(scope="session")
def passthrough_evaluation(
    label_evaluator: LabelEvaluator,
    passthrough_label_model: PolyprobeLabelModel,
    repeated_english_nonsense: DocumentPieceList,
    repeated_nsubj_targets: tuple[list[Tensor], list[Tensor]],
) -> PolyprobeLabelEvaluation:
    index_tuples_list, truths_list = repeated_nsubj_targets
    return label_evaluator.evaluate_label_model_at_selected_pooling(
        passthrough_label_model,
        repeated_english_nonsense.pieces,
        index_tuples_list,
        truths_list,
        False,
        "",
    )


@pytest.fixture(scope="session")
def mean_evaluation(
    label_evaluator: LabelEvaluator,
    mean_label_model: PolyprobeLabelModel,
    repeated_english_nonsense: DocumentPieceList,
    repeated_nsubj_targets: tuple[list[Tensor], list[Tensor]],
) -> PolyprobeLabelEvaluation:
    index_tuples_list, truths_list = repeated_nsubj_targets
    return label_evaluator.evaluate_label_model_at_selected_pooling(
        mean_label_model,
        repeated_english_nonsense.pieces,
        index_tuples_list,
        truths_list,
        False,
        "",
    )


@pytest.fixture
def evaluated_model(
    manager: PolyprobeManager,
    english_nonsense: DocumentPieceList,
    passthrough_label_model: PolyprobeLabelModel,
    passthrough_evaluation: PolyprobeLabelEvaluation,
) -> PolyprobeModel:
    label_model = deepcopy(passthrough_label_model)
    # Use freshly computed thresholds, not the hard-coded label_evaluation fixture.
    label_model.test_evaluation = deepcopy(passthrough_evaluation)
    return PolyprobeModel(
        english_nonsense.lm_name,
        manager.lm_encoder.head_infos,
        [label_model],
        None,
    )


@pytest.fixture
def inferrer(
    registry: PolyprobeRegistry,
    manager: PolyprobeManager,
    evaluated_model: PolyprobeModel,
    device: torch.device,
) -> PolyprobeInferrer:
    return PolyprobeInferrer(
        registry, manager.lm_encoder, evaluated_model, False, False, device
    )


@pytest.fixture(scope="session")
def supported_types(manager: PolyprobeManager) -> set[ActivationType]:
    encoder = manager.lm_encoder.architecture_encoder
    return {
        kind for kind in ACTIVATION_TYPES if encoder.is_activation_type_supported(kind)
    }


@pytest.fixture
def synthetic_evaluation_factory() -> SyntheticEvaluationFactory:
    return make_evaluation
