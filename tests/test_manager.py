# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from common import SyntheticEvaluationFactory

from polyprobe import manager as manager_module
from polyprobe.activations import ActivationStore
from polyprobe.config import (
    EvaluationDatasetConfig,
    EvaluationDatasetSourceConfig,
    RunConfig,
)
from polyprobe.document import DocumentPiece, DocumentPieceList
from polyprobe.evaluation import LabelEvaluator
from polyprobe.lm_encoder import LMEncoder
from polyprobe.manager import PolyprobeManager
from polyprobe.model import (
    PolyprobeLabelEvaluation,
    PolyprobeLabelModel,
    PolyprobeModel,
)
from polyprobe.registry import PolyprobeRegistry
from polyprobe.training.config import TrainingConfig, TrainingDatasetSourceConfig
from polyprobe.training.runner import PolyprobeTrainingRunner

LM_NAME = "test-lm"


@pytest.fixture
def unit_manager(monkeypatch: pytest.MonkeyPatch) -> PolyprobeManager:
    """A fresh manager with mocked infrastructure; never uses the shared manager."""
    encoder = Mock(spec=LMEncoder)
    encoder.head_infos = [(0, 0), (0, 1), (1, 0)]
    registry = Mock(spec=PolyprobeRegistry)
    monkeypatch.setattr(manager_module, "LMEncoder", Mock(return_value=encoder))
    monkeypatch.setattr(
        manager_module, "PolyprobeRegistry", Mock(return_value=registry)
    )
    monkeypatch.setattr(manager_module, "setup_console_logging", Mock())
    return PolyprobeManager(LM_NAME, device=torch.device("cpu"))


@pytest.fixture
def synthetic_label_evaluation(
    synthetic_evaluation_factory: SyntheticEvaluationFactory,
) -> PolyprobeLabelEvaluation:
    return synthetic_evaluation_factory()


def make_model(
    evaluation: PolyprobeLabelEvaluation,
    *,
    lm_name: str = LM_NAME,
    label: str = "example",
    order: tuple[int, ...] = (0, 1),
    head_infos: list[tuple[int, int]] | None = None,
    head_num: int = 0,
) -> PolyprobeModel:
    label_model = PolyprobeLabelModel(
        label,
        order,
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
        [head_num],
        torch.arange(257, dtype=torch.float32).reshape(1, 257) / 256,
        set(),
        deepcopy(evaluation),
        num_head_results_to_pool=1,
    )
    return PolyprobeModel(
        lm_name,
        [(0, 0)] if head_infos is None else head_infos,
        [label_model],
        description=label,
    )


def test_set_model_returns_and_stores_model(
    unit_manager: PolyprobeManager, synthetic_label_evaluation: PolyprobeLabelEvaluation
) -> None:
    model = make_model(synthetic_label_evaluation)

    assert unit_manager.set_model(model) is model
    assert unit_manager.model is model


def test_set_model_rejects_different_lm_without_replacing_current(
    unit_manager: PolyprobeManager, synthetic_label_evaluation: PolyprobeLabelEvaluation
) -> None:
    original = make_model(synthetic_label_evaluation)
    unit_manager.set_model(original)
    incompatible = make_model(synthetic_label_evaluation, lm_name="other-lm")

    with pytest.raises(ValueError, match="other-lm"):
        unit_manager.set_model(incompatible)

    assert unit_manager.model is original


@pytest.mark.parametrize("failure", ["different_lm", "duplicate_label_order"])
def test_merge_failure_preserves_inputs_and_current_model(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    failure: str,
) -> None:
    original = make_model(synthetic_label_evaluation)
    second = make_model(
        synthetic_label_evaluation,
        lm_name="other-lm" if failure == "different_lm" else LM_NAME,
    )
    original_labels = list(original.label_models)
    second_labels = list(second.label_models)
    unit_manager.set_model(original)

    with pytest.raises(ValueError):
        unit_manager.merge_model(second)

    assert unit_manager.model is original
    assert original.label_models == original_labels
    assert second.label_models == second_labels


@pytest.mark.parametrize("second_is_longer", [False, True])
def test_merge_creates_new_list_without_mutating_inputs(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    second_is_longer: bool,
) -> None:
    short = [(0, 0)]
    long = [(0, 0), (0, 1), (1, 0)]
    first = make_model(
        synthetic_label_evaluation, head_infos=short if second_is_longer else long
    )
    # Same label with a different order is deliberately allowed.
    second = make_model(
        synthetic_label_evaluation,
        order=(1, 0),
        head_infos=long if second_is_longer else short,
    )
    first_labels = list(first.label_models)
    second_labels = list(second.label_models)
    unit_manager.set_model(first)

    merged = unit_manager.merge_model(second)

    assert unit_manager.model is merged
    assert merged is not first
    assert merged is not second
    assert merged.label_models == [*first_labels, *second_labels]
    assert merged.label_models is not first.label_models
    assert merged.label_models is not second.label_models
    assert first.label_models == first_labels
    assert second.label_models == second_labels
    assert merged.head_infos == long
    assert merged.description == first.description


def test_merge_updates_min_stop_at_layer(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
) -> None:
    first = make_model(
        synthetic_label_evaluation,
        label="first",
        head_infos=[(0, 0), (0, 1)],
        head_num=0,
    )
    second = make_model(
        synthetic_label_evaluation,
        label="second",
        head_infos=[(0, 0), (0, 1), (1, 0)],
        head_num=2,
    )
    unit_manager.set_model(first)
    assert first.min_stop_at_layer == 1

    merged = unit_manager.merge_model(second)

    assert merged.min_stop_at_layer == 2


def test_merge_requires_current_model(
    unit_manager: PolyprobeManager, synthetic_label_evaluation: PolyprobeLabelEvaluation
) -> None:
    with pytest.raises(ValueError, match="no loaded model"):
        unit_manager.merge_model(make_model(synthetic_label_evaluation))


@pytest.mark.parametrize("produces_model", [False, True])
def test_train_only_replaces_current_model_when_one_is_returned(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    produces_model: bool,
) -> None:
    original = make_model(synthetic_label_evaluation, label="original")
    trained = (
        make_model(synthetic_label_evaluation, label="trained")
        if produces_model
        else None
    )
    unit_manager.set_model(original)
    training_runner = Mock(spec=PolyprobeTrainingRunner)
    training_runner.train.return_value = trained
    monkeypatch.setattr(
        manager_module, "PolyprobeTrainingRunner", Mock(return_value=training_runner)
    )
    # These tests concern result handling, not config validation or batch sizing.
    run_config = cast(RunConfig, SimpleNamespace(specified_maximum_tensor_mebibytes=64))
    training_config = cast(TrainingConfig, SimpleNamespace(end_layer=1))
    source_config = cast(
        TrainingDatasetSourceConfig, Mock(spec=TrainingDatasetSourceConfig)
    )

    result = unit_manager.train(
        run_config=run_config,
        training_dataset_source_config=source_config,
        training_config=training_config,
    )

    assert result is trained
    assert unit_manager.model is (trained if produces_model else original)
    training_runner.train.assert_called_once_with()


@pytest.mark.parametrize("set_current", [False, True])
def test_load_model_controls_whether_current_model_is_replaced(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    set_current: bool,
) -> None:
    original = make_model(synthetic_label_evaluation, label="original")
    loaded = make_model(synthetic_label_evaluation, label="loaded")
    unit_manager.set_model(original)
    # Both decoding boundaries are mocked: this is not a serialization test.
    monkeypatch.setattr(
        manager_module.torch, "load", Mock(return_value={"lm_name": LM_NAME})  # type: ignore[attr-defined]
    )
    monkeypatch.setattr(PolyprobeModel, "from_dict", Mock(return_value=loaded))

    result = unit_manager.load_model("unused.pt", set=set_current)

    assert result is loaded
    assert unit_manager.model is (loaded if set_current else original)


@pytest.mark.parametrize("set_current", [False, True])
def test_load_rejects_different_lm_even_without_setting_model(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    set_current: bool,
) -> None:
    original = make_model(synthetic_label_evaluation)
    unit_manager.set_model(original)
    monkeypatch.setattr(
        manager_module.torch, "load", Mock(return_value={"lm_name": "other-lm"})  # type: ignore[attr-defined]
    )
    from_dict = Mock()
    monkeypatch.setattr(PolyprobeModel, "from_dict", from_dict)

    with pytest.raises(ValueError, match="other-lm"):
        unit_manager.load_model("unused.pt", set=set_current)

    assert unit_manager.model is original
    from_dict.assert_not_called()


def test_save_without_examples(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    tmp_path: Path,
) -> None:
    model = make_model(synthetic_label_evaluation)
    evaluation = model.label_models[0].test_evaluation
    evaluation.diagnostic_log_lines = {"All labelled": ["private"]}
    unit_manager.set_model(model)
    path = tmp_path / "redacted.pt"
    unit_manager.save_model(path, save_diagnostic_examples=False)
    assert (
        unit_manager.load_model(path)
        .label_models[0]
        .test_evaluation.diagnostic_log_lines
        == {}
    )
    assert evaluation.diagnostic_log_lines == {"All labelled": ["private"]}


def test_save_and_load_model_round_trip(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    tmp_path: Path,
) -> None:
    original = make_model(synthetic_label_evaluation)
    unit_manager.set_model(original)
    path = tmp_path / "model.pt"

    unit_manager.save_model(path)
    assert path.is_file()

    unit_manager.model = None
    loaded = unit_manager.load_model(path)

    assert loaded is unit_manager.model
    assert loaded is not original
    assert loaded.lm_name == original.lm_name
    assert loaded.description == original.description
    assert loaded.head_infos == original.head_infos
    assert len(loaded.label_models) == len(original.label_models) == 1

    actual = loaded.label_models[0]
    expected = original.label_models[0]
    assert actual is not expected
    assert isinstance(actual.test_evaluation, PolyprobeLabelEvaluation)

    for descriptor in fields(PolyprobeLabelModel):
        if descriptor.name != "weights":
            assert getattr(actual, descriptor.name) == getattr(
                expected, descriptor.name
            ), descriptor.name

    torch.testing.assert_close(
        actual.weights,
        expected.weights,
        rtol=0,
        atol=0,
    )


def test_evaluate_rejects_zero_selected_heads(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    tmp_path: Path,
) -> None:
    model = make_model(synthetic_label_evaluation, label="nsubj")
    model.label_models[0].num_head_results_to_pool = 0
    unit_manager.set_model(model)

    with pytest.raises(
        ValueError, match="num_head_results_to_pool must be positive, got 0"
    ):
        unit_manager.evaluate(
            run_config=RunConfig(),
            evaluation_dataset_source_config=EvaluationDatasetSourceConfig(
                dataset_configs=[EvaluationDatasetConfig("fixture", "Fixture")]
            ),
            plots_dir=tmp_path,
        )


def test_evaluate_passes_all_label_models_training_datasets_to_each_source_request(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = make_model(synthetic_label_evaluation, label="nsubj")
    second = make_model(synthetic_label_evaluation, label="obj")
    common = ("SourceA", "shared")
    first.label_models[0].trained_on_dataset_descriptions = {
        common,
        ("SourceA", "first"),
    }
    second.label_models[0].trained_on_dataset_descriptions = {
        common,
        ("SourceB", "first"),
    }
    unit_manager.set_model(first)
    unit_manager.merge_model(second)

    source = Mock()
    source.get_test_dataset.return_value = DocumentPieceList([], LM_NAME)
    monkeypatch.setattr(
        unit_manager.registry,
        "get_dataset_source_type",
        Mock(return_value=Mock(return_value=source)),
    )
    monkeypatch.setattr(manager_module, "LabelEvaluator", Mock())
    unit_manager.evaluate(
        run_config=RunConfig(specified_maximum_tensor_mebibytes=64),
        evaluation_dataset_source_config=EvaluationDatasetSourceConfig(
            dataset_configs=[
                EvaluationDatasetConfig("one", "One"),
                EvaluationDatasetConfig("two", "Two"),
            ]
        ),
    )
    calls = source.get_test_dataset.call_args_list
    assert [call.args[0] for call in calls] == ["one", "two"]
    for call in calls:
        assert call.args[3] == {common, ("SourceA", "first"), ("SourceB", "first")}


@pytest.fixture
def make_single_head_evaluator(
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    registry: PolyprobeRegistry,
) -> Callable[[], tuple[LabelEvaluator, PolyprobeLabelModel]]:
    encoder = Mock(spec=LMEncoder)
    encoder.head_infos = [(0, 0)]
    encoder.architecture = "test"

    def encode(pieces: list[DocumentPiece], *_: object) -> ActivationStore:
        values = [torch.arange(piece.input_ids.shape[1]) for piece in pieces]
        boundaries = [0]
        for tokens in values:
            boundaries.append(boundaries[-1] + len(tokens))
        return ActivationStore(
            {"k": torch.cat(values).float().reshape(1, -1, 1)}, boundaries
        )

    encoder.encode.side_effect = encode
    subject = make_model(synthetic_label_evaluation).label_models[0]
    subject.probe_component_names = ["LeftKProbeComponent"]
    subject.weights = torch.ones(1, 2)

    def make_evaluator() -> tuple[LabelEvaluator, PolyprobeLabelModel]:
        evaluator = LabelEvaluator(
            registry,
            encoder,
            RunConfig(),
            subject.probe_name,
            {},
            subject.probe_component_names,
            1,
            torch.device("cpu"),
        )
        return evaluator, subject

    return make_evaluator


def test_dataset_evaluation_is_independent_of_order(
    make_single_head_evaluator: Callable[
        [], tuple[LabelEvaluator, PolyprobeLabelModel]
    ],
    english_nonsense: DocumentPieceList,
) -> None:
    piece = english_nonsense.pieces[0]

    def evaluate(candidate_counts: list[int]) -> dict[int, PolyprobeLabelEvaluation]:
        evaluator, subject = make_single_head_evaluator()
        results = {}
        for count in candidate_counts:
            # Each dataset fits in memory as a single piece, but the larger
            # piece cannot fit into the smaller dataset's initial tuple budget.
            positions = torch.arange(count)
            pairs = torch.stack((positions, positions), dim=1)
            results[count] = evaluator.evaluate_label_model_at_selected_pooling(
                subject, [piece], [pairs], [positions == 0], False, "test"
            )
        return results

    individual = {**evaluate([2]), **evaluate([5])}
    assert evaluate([5, 2]) == individual
    assert evaluate([2, 5]) == individual


@pytest.mark.parametrize(
    "cap",
    [
        pytest.param(1, id="below-selected-pooling-breadth"),
        pytest.param(2, id="shorter-than-stored-curves"),
    ],
)
def test_evaluate_plots_with_pooling_cap(
    unit_manager: PolyprobeManager,
    synthetic_label_evaluation: PolyprobeLabelEvaluation,
    english_nonsense: DocumentPieceList,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cap: int,
) -> None:
    pytest.importorskip("matplotlib")
    # Three stored curve points, two selected heads, one scalar feature per head.
    encoder = cast(Mock, unit_manager.lm_encoder)
    encoder.head_infos = [(0, 0), (0, 1), (0, 2)]
    model = make_model(
        synthetic_label_evaluation, label="nsubj", head_infos=encoder.head_infos
    )
    subject = model.label_models[0]
    subject.head_nums = [0, 1, 2]
    subject.num_head_results_to_pool = 2
    subject.probe_component_names = ["LeftKProbeComponent"]
    subject.pooler_name = "MeanPooler"
    subject.weights = torch.ones(3, 2)  # One coefficient and one bias per head.
    subject.unpooled_evaluation_scores = {
        "train": [0.5] * 3,
        "dev": [0.5] * 3,
        "test": [0.5] * 3,
    }
    subject.pooled_evaluation_scores = subject.unpooled_evaluation_scores.copy()
    subject.positive_prevalences = {"train": 0.1, "dev": 0.1, "test": 0.1}
    subject.num_positive_index_tuples = {"train": 1, "dev": 1, "test": 1}
    unit_manager.set_model(model)

    num_tokens = english_nonsense.pieces[0].input_ids.shape[1]
    encoder.architecture = "test"
    encoder.encode.return_value = ActivationStore(
        {
            "k": torch.arange(3 * num_tokens, dtype=torch.float32).reshape(
                3, num_tokens, 1
            )
        },
        [0, num_tokens],
    )
    unit_manager.registry = PolyprobeRegistry()
    source = Mock()
    source.get_test_dataset.return_value = english_nonsense
    monkeypatch.setattr(
        unit_manager.registry,
        "get_dataset_source_type",
        Mock(return_value=Mock(return_value=source)),
    )

    unit_manager.evaluate(
        run_config=RunConfig(
            max_heads_to_pool=cap,
            specified_maximum_tensor_mebibytes=1,
            show_progress=False,
        ),
        evaluation_dataset_source_config=EvaluationDatasetSourceConfig(
            dataset_configs=[EvaluationDatasetConfig("fixture", "Fixture")],
            num_test_sentences=1,
        ),
        plots_dir=tmp_path,
    )

    for suffix in ("png", "svg"):
        assert (tmp_path / f"nsubj-0-1.{suffix}").stat().st_size > 0


def test_duplicate_evaluation_dataset_labels_are_rejected() -> None:
    with pytest.raises(
        ValueError, match="Duplicate evaluation dataset label: 'English'"
    ):
        EvaluationDatasetSourceConfig(
            [
                EvaluationDatasetConfig("UD_English-EWT", "English"),
                EvaluationDatasetConfig("UD_English-GUM", "English"),
            ]
        )


@pytest.mark.model
def test_train_plots_multi_head_passthrough_curves(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    manager = PolyprobeManager("facebook/opt-125m", device="cpu")
    model = manager.train(
        run_config=RunConfig(
            max_heads_to_pool=2,
            specified_maximum_tensor_mebibytes=256,
            show_progress=False,
        ),
        training_config=TrainingConfig(
            pooler_name="PassthroughPooler",
            probe_component_names=("LeftKProbeComponent", "RightQProbeComponent"),
            end_layer=1,
            max_epochs=1,
            evaluate_every_n_epochs=1,
            min_pos_labels=1,
        ),
        training_dataset_source_config=TrainingDatasetSourceConfig(
            ["all_splits"],
            ["nsubj"],
            dataset_source_kwargs={"location": str(Path(__file__).parent / "ud")},
            num_train_sentences_per_dataset=2,
            num_dev_sentences_per_dataset=2,
            num_test_sentences_per_dataset=2,
        ),
        plots_dir=tmp_path,
    )

    assert model is not None
    subject = model.label_models[0]
    for split in ("train", "dev", "test"):
        assert len(subject.unpooled_evaluation_scores[split]) == 2
        assert len(subject.pooled_evaluation_scores[split]) == 1
    assert subject.num_head_results_to_pool == 1
    assert subject.test_evaluation.head_nums == subject.head_nums[:1]
    stem = f"{subject.label}-{'-'.join(map(str, subject.order))}"
    for suffix in ("png", "svg"):
        assert (tmp_path / f"{stem}.{suffix}").stat().st_size > 0
