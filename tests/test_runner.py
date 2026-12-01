# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from common import SyntheticEvaluationFactory

from polyprobe.activations import ActivationStore, MemoryBackedActivationStore
from polyprobe.batching import BatchSizeManager
from polyprobe.config import RunConfig
from polyprobe.document import DocumentPiece, DocumentPieceList
from polyprobe.evaluation import LabelEvaluator
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import (
    DatasetSourceUsage,
    PolyprobeLabelEvaluation,
    PolyprobeLabelModel,
)
from polyprobe.training import runner as runner_module
from polyprobe.training.config import TrainingConfig, TrainingDatasetSourceConfig
from polyprobe.training.runner import PolyprobeTrainingRunner
from polyprobe.training.training_data import (
    HeadModelDataWrapper,
    LabelModelTrainingData,
    TrainingDatasetGroup,
)

EvaluationFactory = Callable[[float, int], PolyprobeLabelEvaluation]
USAGES: tuple[DatasetSourceUsage, ...] = ("train", "dev", "test")


@pytest.fixture
def runner() -> PolyprobeTrainingRunner:
    instance = object.__new__(PolyprobeTrainingRunner)
    instance.device = torch.device("cpu")
    instance.head_infos = [(0, head) for head in range(8)]
    instance.description = "runner test"
    instance.plots_dir = None
    instance.end_layer = 1
    instance.required_activation_types = set()
    instance.probe_component_names = []
    instance.run_config = cast(
        RunConfig,
        SimpleNamespace(
            show_progress=False,
            initial_document_encoding_batch_size=2,
            specified_maximum_tensor_mebibytes=None,
        ),
    )
    instance.training_config = cast(
        TrainingConfig,
        SimpleNamespace(
            min_evaluation_delta=0.125,
            max_evaluations_without_improvement=3,
            probe_name="probe",
            probe_kwargs={},
            pooler_name="pooler",
            pooler_kwargs={},
            index_tuple_selector_name="selector",
            index_tuple_selector_kwargs={},
            scorer_name="scorer",
            scorer_kwargs={},
            truther_name="truther",
            truther_kwargs={},
        ),
    )
    instance.training_dataset_source_config = TrainingDatasetSourceConfig(
        dataset_identifiers=["example"],
        labels=["example"],
    )
    return instance


@pytest.fixture
def evaluation_factory(
    synthetic_evaluation_factory: SyntheticEvaluationFactory,
) -> EvaluationFactory:
    def make(score: float, head: int) -> PolyprobeLabelEvaluation:
        evaluation = synthetic_evaluation_factory()
        evaluation.score = score
        evaluation.head_nums = [head]
        evaluation.epoch = 2
        return evaluation

    return make


def make_label_model() -> PolyprobeLabelModel:
    return PolyprobeLabelModel(
        "example",
        (0, 1),
        "probe",
        {},
        [],
        "pooler",
        {},
        "selector",
        {},
        "scorer",
        {},
        "truther",
        {},
        [0, 1, 2],
        torch.zeros((3, 2)),
        set(),
        # The runner also populates this field after constructing the model.
        test_evaluation=cast(PolyprobeLabelEvaluation, None),
    )


@pytest.mark.parametrize(
    "new_score, initial_count, expected_count, replaces_checkpoint",
    [
        (0.75, 2, 0, True),  # Improvement exceeds delta.
        (0.625, 1, 2, True),  # Exactly delta: checkpoint, but no reset.
        (0.5625, 1, 2, True),  # Small improvement still saves weights.
        (0.5, 1, 2, False),  # Tie.
        (0.25, 1, 2, False),  # Regression.
        (0.75, 3, 3, False),  # Exhausted heads remain frozen.
    ],
)
def test_track_improvements(
    runner: PolyprobeTrainingRunner,
    evaluation_factory: EvaluationFactory,
    new_score: float,
    initial_count: int,
    expected_count: int,
    replaces_checkpoint: bool,
) -> None:
    old = evaluation_factory(0.5, 0)
    new = evaluation_factory(new_score, 0)
    old_weights = torch.tensor([1.0, 2.0])
    incoming_weights = torch.tensor([[10.0, 20.0]])
    wrapper = HeadModelDataWrapper(old, initial_count, old_weights.clone())

    runner._track_improvements([new], incoming_weights, [wrapper])

    assert wrapper.evaluations_without_improvement == expected_count
    assert wrapper.evaluation is (new if replaces_checkpoint else old)
    expected_weights = (
        incoming_weights[0].clone() if replaces_checkpoint else old_weights
    )
    torch.testing.assert_close(wrapper.weights, expected_weights)
    assert wrapper.weights.device.type == "cpu"
    incoming_weights.fill_(-100.0)
    torch.testing.assert_close(wrapper.weights, expected_weights)


def test_track_improvements_keeps_heads_independent(
    runner: PolyprobeTrainingRunner, evaluation_factory: EvaluationFactory
) -> None:
    old_second = evaluation_factory(0.75, 1)
    wrappers = [
        HeadModelDataWrapper(evaluation_factory(0.25, 0), 2, torch.tensor([1.0])),
        HeadModelDataWrapper(old_second, 1, torch.tensor([2.0])),
    ]
    improved = evaluation_factory(0.75, 0)

    runner._track_improvements(
        [improved, evaluation_factory(0.5, 1)],
        torch.tensor([[10.0], [20.0]]),
        wrappers,
    )

    assert [w.evaluations_without_improvement for w in wrappers] == [0, 2]
    assert wrappers[0].evaluation is improved
    assert wrappers[1].evaluation is old_second
    torch.testing.assert_close(wrappers[0].weights, torch.tensor([10.0]))
    torch.testing.assert_close(wrappers[1].weights, torch.tensor([2.0]))


@pytest.mark.parametrize("split_name", ["train", "dev", "test"])
@pytest.mark.parametrize("truths", [[], [0, 0], [1, 1], [0, 1]])
def test_all_splits_have_pos_and_neg(
    runner: PolyprobeTrainingRunner, split_name: str, truths: list[int]
) -> None:
    splits = {
        name: SimpleNamespace(truths_list=[torch.tensor([0, 1])], num_pos_labels=1)
        for name in ("train", "dev", "test")
    }
    splits[split_name] = SimpleNamespace(
        truths_list=[torch.tensor(truths)], num_pos_labels=sum(truths)
    )
    data = cast(LabelModelTrainingData, SimpleNamespace(splits=splits))

    assert runner._all_splits_have_pos_and_neg(data) is (truths == [0, 1])


@pytest.mark.parametrize("include_subword", [False, True])
def test_sorted_labels_and_orders(
    runner: PolyprobeTrainingRunner,
    german_switched: DocumentPieceList,
    include_subword: bool,
) -> None:
    runner.training_dataset_source_config = cast(
        TrainingDatasetSourceConfig,
        SimpleNamespace(
            labels=["_subword"] if include_subword else [], dataset_descriptions=set()
        ),
    )
    group = cast(TrainingDatasetGroup, SimpleNamespace(train=german_switched))
    expected = [
        ("nsubj", (0, 1)),
        ("nsubj", (1, 0)),
        ("obj", (0, 1)),
        ("obj", (1, 0)),
    ]
    if include_subword:
        expected.append(("_subword", (0, 1)))

    assert runner._get_sorted_labels_and_orders(group) == expected


@pytest.mark.parametrize(
    "dev_scores, expected_prefix", [([0.5, 0.875, 0.75], 2), ([0.875, 0.875, 0.5], 1)]
)
def test_pooling_uses_dev_selection_and_correct_split_offsets(
    runner: PolyprobeTrainingRunner,
    evaluation_factory: EvaluationFactory,
    monkeypatch: pytest.MonkeyPatch,
    dev_scores: list[float],
    expected_prefix: int,
) -> None:
    model = make_label_model()
    splits: dict[DatasetSourceUsage, SimpleNamespace] = {
        usage: SimpleNamespace(
            pieces=[object() for _ in range(size)],
            index_tuples_list=[torch.tensor([[0, 1]]) for _ in range(size)],
            truths_list=[torch.tensor([1]) for _ in range(size)],
        )
        for usage, size in zip(USAGES, (2, 3, 1), strict=True)
    }
    data = cast(LabelModelTrainingData, SimpleNamespace(**splits))
    scores: dict[DatasetSourceUsage, list[float]] = {
        "train": [0.875, 0.75, 0.5],
        "dev": dev_scores,
        "test": [0.5, 0.75, 1.0],
    }
    pooled = {
        usage: [evaluation_factory(score, head) for head, score in enumerate(values)]
        for usage, values in scores.items()
    }
    unpooled = {
        usage: [
            evaluation_factory(score / 2, head) for head, score in enumerate(values)
        ]
        for usage, values in scores.items()
    }
    # Each split has distinct counts and prevalence. All evaluations within
    # one split describe the same underlying candidates.
    split_counts: dict[DatasetSourceUsage, tuple[int, int]] = {
        "train": (20, 100),
        "dev": (30, 120),
        "test": (10, 200),
    }

    for usage, (num_positive, num_candidates) in split_counts.items():
        for evaluation in [*pooled[usage], *unpooled[usage]]:
            evaluation.num_positive_index_tuples = num_positive
            evaluation.num_index_tuples = num_candidates
    evaluate = Mock(side_effect=[(unpooled[usage], pooled[usage]) for usage in USAGES])
    evaluator = Mock(spec=LabelEvaluator)
    evaluator.evaluate_label_model_across_pooling_prefixes = evaluate
    evaluator.get_label_model_evaluation_log_lines.return_value = []
    runner.label_evaluator = cast(LabelEvaluator, evaluator)
    runner.scorer = Mock()
    store = cast(MemoryBackedActivationStore, Mock(spec=MemoryBackedActivationStore))
    monkeypatch.setattr(
        runner_module, "get_label_model_description_log_lines", Mock(return_value=[])
    )

    runner._evaluate_pooling_and_add_results_to_label_model(model, data, store)

    assert model.num_head_results_to_pool == expected_prefix
    assert model.test_evaluation is pooled["test"][expected_prefix - 1]
    assert [call.args[8] for call in evaluate.call_args_list] == [0, 2, 5]
    for usage, call in zip(USAGES, evaluate.call_args_list, strict=True):
        assert call.args[0] is model
        assert call.args[2] is splits[usage].pieces
        assert call.args[3] is splits[usage].index_tuples_list
        assert call.args[4] is splits[usage].truths_list
        assert call.args[7] is store
        assert model.pooled_evaluation_scores[usage] == scores[usage]
        assert model.unpooled_evaluation_scores[usage] == [
            e.score for e in unpooled[usage]
        ]
        expected_positive, expected_candidates = split_counts[usage]
        assert model.num_positive_index_tuples[usage] == expected_positive
        assert model.positive_prevalences[usage] == pytest.approx(
            expected_positive / expected_candidates
        )


@pytest.mark.parametrize("num_pieces", [0, 1, 4, 5])
def test_encode_pieces_preserves_batch_ranges(
    runner: PolyprobeTrainingRunner, monkeypatch: pytest.MonkeyPatch, num_pieces: int
) -> None:
    pieces = [cast(DocumentPiece, Mock(spec=DocumentPiece)) for _ in range(num_pieces)]
    activations = [Mock(spec=ActivationStore) for _ in range((num_pieces + 1) // 2)]
    encode = Mock(side_effect=activations)
    encoder = Mock(spec=LMEncoder)
    encoder.encode = encode
    runner.lm_encoder = cast(LMEncoder, encoder)
    store = Mock(spec=MemoryBackedActivationStore)
    manager = Mock(spec=BatchSizeManager)
    manager.batch_size_to_attempt.return_value = nullcontext([2])
    monkeypatch.setattr(runner_module, "BatchSizeManager", Mock(return_value=manager))

    runner._encode_pieces(cast(MemoryBackedActivationStore, store), pieces)

    ranges = [(start, min(start + 2, num_pieces)) for start in range(0, num_pieces, 2)]
    assert encode.call_count == len(ranges)
    assert store.write.call_count == len(ranges)
    for idx, (start, end) in enumerate(ranges):
        assert encode.call_args_list[idx].args[0] == pieces[start:end]
        assert encode.call_args_list[idx].args[1] == runner.required_activation_types
        assert encode.call_args_list[idx].args[2] == runner.end_layer
        assert store.write.call_args_list[idx].args == (activations[idx], start, end)


@pytest.mark.parametrize(
    "capacity, expected_size, expected_ranges",
    [
        (3, [1, 3], [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
        (4, [1, 4], [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
        (8, [2, 4], [(1, 3), (3, 5), (5, 6)]),
        (40, [5, 4], [(1, 6)]),
    ],
)
def test_train_label_batches_and_keeps_ranked_weights_aligned(
    runner: PolyprobeTrainingRunner,
    evaluation_factory: EvaluationFactory,
    monkeypatch: pytest.MonkeyPatch,
    capacity: int,
    expected_size: list[int],
    expected_ranges: list[tuple[int, int]],
) -> None:
    data = cast(
        LabelModelTrainingData,
        SimpleNamespace(
            train=SimpleNamespace(
                index_tuples_list=[torch.zeros((2, 2)), torch.zeros((2, 2))]
            )
        ),
    )
    store = cast(MemoryBackedActivationStore, Mock(spec=MemoryBackedActivationStore))
    seen_ranges: list[tuple[int, int]] = []
    scores = {1: 0.5, 2: 0.875, 3: 0.25, 4: 0.75, 5: 0.625}

    def train_batch(
        mbas: MemoryBackedActivationStore,
        training_data: LabelModelTrainingData,
        start: int,
        end: int,
        boundaries: list[int],
        batch_size: list[int],
    ) -> list[HeadModelDataWrapper]:
        assert mbas is store
        assert training_data is data
        assert boundaries == [0, 2, 4]
        assert batch_size == expected_size
        seen_ranges.append((start, end))
        return [
            HeadModelDataWrapper(
                evaluation_factory(scores[head], head), 0, torch.tensor([float(head)])
            )
            for head in range(start, end)
        ]

    monkeypatch.setattr(runner, "_train_label_batch", train_batch)
    monkeypatch.setattr(runner, "_log_head_evaluation", Mock())
    evaluate_pooling = Mock()
    monkeypatch.setattr(
        runner, "_evaluate_pooling_and_add_results_to_label_model", evaluate_pooling
    )
    monkeypatch.setattr(runner_module, "empty_cache", Mock())

    model = runner._train_label_and_order(
        "example", (0, 1), capacity, store, data, 1, 6
    )

    assert model.trained_on_dataset_descriptions == {
        ("UDDependencyCausalDatasetSource", "example")
    }
    assert seen_ranges == expected_ranges
    assert model.head_nums == [2, 4, 5, 1, 3]
    torch.testing.assert_close(
        model.weights, torch.tensor([[2.0], [4.0], [5.0], [1.0], [3.0]])
    )
    assert model.weights.device.type == "cpu"
    evaluate_pooling.assert_called_once_with(model, data, store)


def test_encode_pieces_retries_after_partial_write(
    runner: PolyprobeTrainingRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SimulatedMemoryFailure(Exception):
        pass

    # Exercise retry orchestration without depending on the real exception's
    # constructor or BatchSizeManager's memory detection/reduction algorithm.
    monkeypatch.setattr(
        runner_module, "BatchingMemoryException", SimulatedMemoryFailure
    )
    pieces = [cast(DocumentPiece, Mock(spec=DocumentPiece)) for _ in range(5)]
    first = Mock(spec=ActivationStore)
    retried = [Mock(spec=ActivationStore) for _ in range(3)]
    encode = Mock(side_effect=[first, SimulatedMemoryFailure(), *retried])
    encoder = Mock(spec=LMEncoder)
    encoder.encode = encode
    runner.lm_encoder = cast(LMEncoder, encoder)
    runner.run_config.initial_document_encoding_batch_size = 3
    store = Mock(spec=MemoryBackedActivationStore)
    manager = Mock(spec=BatchSizeManager)
    manager.batch_size_to_attempt.side_effect = [nullcontext([3]), nullcontext([2])]
    monkeypatch.setattr(runner_module, "BatchSizeManager", Mock(return_value=manager))

    runner._encode_pieces(cast(MemoryBackedActivationStore, store), pieces)

    assert [call.args[0] for call in encode.call_args_list] == [
        pieces[:3],
        pieces[3:5],
        pieces[:2],
        pieces[2:4],
        pieces[4:5],
    ]
    assert [call.args for call in store.write.call_args_list] == [
        (first, 0, 3),
        (retried[0], 0, 2),
        (retried[1], 2, 4),
        (retried[2], 4, 5),
    ]
    assert manager.batch_size_to_attempt.call_count == 2
