# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from random import Random
from shutil import copyfile
from unittest.mock import Mock

import pytest

from polyprobe.document import DocumentPieceList, MatchedTrainingToken, TrainingLabel
from polyprobe.manager import PolyprobeManager
from polyprobe.training.config import TrainingDatasetSourceConfig
from polyprobe.training.dataset_sources.ud_dependency_dataset_source import (
    UDDependencyCausalDatasetSource,
)

pytestmark = pytest.mark.model

UD_ROOT = Path(__file__).resolve().parent / "ud"


def _source(
    manager: PolyprobeManager,
    location: Path = UD_ROOT,
    *,
    max_tokens: int = 200,
    use_enhanced_ud: bool = False,
) -> UDDependencyCausalDatasetSource:
    return UDDependencyCausalDatasetSource(
        manager.lm_encoder,
        47,
        {
            "location": str(location),
            "max_tokens": max_tokens,
            "use_enhanced_ud": use_enhanced_ud,
        },
    )


def _perform_dataset_split_checks(
    split: DocumentPieceList | None,
    num: int,
    labels: list[str],
    names: list[str],
) -> None:
    if split is None:
        assert num == 0
        return
    else:
        assert len(split.pieces) == num
        for piece in split.pieces:
            assert piece.text == "The dog chased the cat."
            assert any(name in piece.identifier for name in names)

            assert piece.training_tokens == {
                0: MatchedTrainingToken(
                    idx=0, training_offsets=(0, 3), matching_lm_token_idxs=[0]
                ),
                1: MatchedTrainingToken(
                    idx=1, training_offsets=(4, 7), matching_lm_token_idxs=[1]
                ),
                2: MatchedTrainingToken(
                    idx=2, training_offsets=(8, 14), matching_lm_token_idxs=[2]
                ),
                3: MatchedTrainingToken(
                    idx=3, training_offsets=(15, 18), matching_lm_token_idxs=[3]
                ),
                4: MatchedTrainingToken(
                    idx=4, training_offsets=(19, 22), matching_lm_token_idxs=[4]
                ),
                5: MatchedTrainingToken(
                    idx=5, training_offsets=(22, 23), matching_lm_token_idxs=[5]
                ),
            }
            assert len(piece.training_labels) == len(labels)
            if "nsubj" in labels:
                assert (
                    TrainingLabel(
                        name="nsubj", training_token_idxs=(1, 2), order=(0, 1)
                    )
                    in piece.training_labels
                )
            if "obj" in labels:
                assert (
                    TrainingLabel(name="obj", training_token_idxs=(2, 4), order=(1, 0))
                    in piece.training_labels
                )


@pytest.mark.parametrize(
    (
        "repository, num_train_sentences, num_dev_sentences, num_test_sentences, labels, error"
    ),
    [
        ("all_splits", 3, 3, 3, ["nsubj", "obj"], False),
        ("all_splits", 2, 0, 2, ["nsubj"], False),
        ("two_splits", 2, 2, 2, ["obj"], False),
        ("two_splits", 3, 0, 3, ["nsubj"], False),
        ("two_splits", 3, 3, 0, ["obj"], False),
        ("all_splits", 3, 3, 4, ["nsubj", "obj"], True),
        ("all_splits", 0, 0, 0, ["nsubj", "obj"], True),
        ("two_splits", 3, 3, 3, ["nsubj", "obj"], True),
        ("two_splits", 10, 0, 0, ["nsubj", "obj"], True),
    ],
)
def test_ud_dataset_source_splits(
    manager: PolyprobeManager,
    repository: str,
    num_train_sentences: int,
    num_dev_sentences: int,
    num_test_sentences: int,
    labels: list[str],
    error: bool,
) -> None:
    dataset_source = _source(manager)
    if error:
        with pytest.raises(ValueError):
            dataset_source.get_dataset(
                repository,
                num_train_sentences,
                num_dev_sentences,
                num_test_sentences,
                labels,
                set(),
            )
    else:
        train_dpl, dev_dpl, test_dpl = dataset_source.get_dataset(
            repository,
            num_train_sentences,
            num_dev_sentences,
            num_test_sentences,
            labels,
            set(),
        )
        _perform_dataset_split_checks(
            train_dpl,
            num_train_sentences,
            labels,
            ["train", "test"] if repository == "two_splits" else ["train"],
        )
        _perform_dataset_split_checks(
            dev_dpl,
            num_dev_sentences,
            labels,
            ["train", "test"] if repository == "two_splits" else ["dev"],
        )
        _perform_dataset_split_checks(
            test_dpl,
            num_test_sentences,
            labels,
            ["train", "test"] if repository == "two_splits" else ["test"],
        )


@pytest.mark.parametrize(
    (
        "piece_num, text, identifier, input_ids, lm_offsets, training_tokens, training_labels"
    ),
    [
        (
            1,
            "donc du coup.",
            "special_token_types (no sentence id supplied)",
            [15007, 66, 3845, 15706, 13],
            [(0, 3), (3, 4), (4, 7), (7, 12), (12, 13)],
            {
                0: MatchedTrainingToken(
                    idx=0, training_offsets=(0, 4), matching_lm_token_idxs=[0, 1]
                ),
                1: MatchedTrainingToken(
                    idx=1, training_offsets=(5, 7), matching_lm_token_idxs=[2]
                ),
                2: MatchedTrainingToken(
                    idx=2, training_offsets=(8, 12), matching_lm_token_idxs=[3]
                ),
                3: MatchedTrainingToken(
                    idx=3, training_offsets=(12, 13), matching_lm_token_idxs=[4]
                ),
            },
            {
                TrainingLabel(name="case", training_token_idxs=(1, 2), order=(0, 1)),
                TrainingLabel(name="det", training_token_idxs=(1, 2), order=(0, 1)),
                TrainingLabel(name="advmod", training_token_idxs=(0, 2), order=(0, 1)),
            },
        ),
        (
            0,
            "vom Vater.",
            "special_1",
            [85, 316, 647, 962, 13],
            [(0, 1), (1, 3), (3, 5), (5, 9), (9, 10)],
            {
                0: MatchedTrainingToken(
                    idx=0, training_offsets=(0, 2), matching_lm_token_idxs=[0, 1]
                ),
                1: MatchedTrainingToken(
                    idx=1, training_offsets=(2, 3), matching_lm_token_idxs=[1]
                ),
                2: MatchedTrainingToken(
                    idx=2, training_offsets=(4, 9), matching_lm_token_idxs=[2, 3]
                ),
            },
            {
                TrainingLabel(name="case", training_token_idxs=(0, 2), order=(0, 1)),
                TrainingLabel(name="det", training_token_idxs=(1, 2), order=(0, 1)),
            },
        ),
    ],
)
def test_special_token_types(
    manager: PolyprobeManager,
    piece_num: int,
    text: str,
    identifier: str,
    input_ids: list[int],
    lm_offsets: list[tuple[int, int]],
    training_tokens: dict[int, MatchedTrainingToken],
    training_labels: set[TrainingLabel],
) -> None:
    dataset_source = _source(manager)
    test_dpl = dataset_source.get_test_dataset(
        "special_token_types", 5, ["advmod", "det", "case"], set()
    )

    assert len(test_dpl.pieces) == 2
    piece = test_dpl.pieces[piece_num]
    assert piece.text == text
    assert piece.identifier == identifier
    assert piece.input_ids.tolist()[0] == input_ids
    assert piece.lm_offsets == lm_offsets
    assert piece.training_tokens == training_tokens
    assert piece.training_labels == training_labels
    assert test_dpl.lm_name == "Qwen/Qwen3-4B"
    assert test_dpl.assigned_training_labels_and_orders == {
        ("advmod", (0, 1)),
        ("case", (0, 1)),
        ("det", (0, 1)),
    }


@pytest.mark.parametrize(
    ("max_tokens, num_test_pieces, error"),
    [
        (6, 2, False),
        (6, 3, False),
        (5, 2, False),
        (5, 3, True),
        (2, 1, False),
        (2, 2, True),
        (1, 1, True),
    ],
)
def test_max_tokens(
    manager: PolyprobeManager,
    max_tokens: int,
    num_test_pieces: int,
    error: bool,
) -> None:
    dataset_source = _source(manager, max_tokens=max_tokens)
    if error:
        with pytest.raises(ValueError):
            dataset_source.get_test_dataset(
                "different_lengths", num_test_pieces, ["advmod", "det", "case"], set()
            ),
    else:
        test_dpl = dataset_source.get_test_dataset(
            "different_lengths", num_test_pieces, ["advmod", "det", "case"], set()
        )
        assert len(test_dpl.pieces) == num_test_pieces


def test_get_document_piece_splits(
    manager: PolyprobeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_source = _source(manager)

    labels = ["nsubj", "obj"]

    training_dataset_source_config = TrainingDatasetSourceConfig(
        dataset_source_name="UDDependencyCausalDatasetSource",
        dataset_source_kwargs={"location": str(UD_ROOT)},
        dataset_identifiers=["all_splits", "two_splits"],
        num_train_sentences_per_dataset=2,
        num_dev_sentences_per_dataset=2,
        num_test_sentences_per_dataset=2,
        labels=labels,
    )

    get_dataset = Mock(wraps=dataset_source.get_dataset)
    monkeypatch.setattr(dataset_source, "get_dataset", get_dataset)
    training_dataset_group = dataset_source.get_document_piece_splits(
        training_dataset_source_config
    )

    assert [(call.args[0], call.args[-1]) for call in get_dataset.call_args_list] == [
        ("all_splits", set()),
        ("two_splits", set()),
    ]

    # Each dataset contributes two pieces to each split.
    assert len(training_dataset_group.train.pieces) == 4
    assert len(training_dataset_group.dev.pieces) == 4
    assert len(training_dataset_group.test.pieces) == 4

    # Every returned piece must match at least one requested label.
    for split in (
        training_dataset_group.train.pieces,
        training_dataset_group.dev.pieces,
        training_dataset_group.test.pieces,
    ):
        for piece in split:
            assert any(label.name in labels for label in piece.training_labels)


def test_get_test_dataset(
    manager: PolyprobeManager,
) -> None:
    dataset_source = _source(manager)

    labels = ["nsubj", "obj"]

    test_dpl = dataset_source.get_test_dataset(
        "all_splits",
        3,
        labels,
        set(),
    )

    assert len(test_dpl.pieces) == 3

    for piece in test_dpl.pieces:
        assert "test" in piece.identifier

        assert any(label.name in labels for label in piece.training_labels)


def test_one_lm_token_spans_multiple_ud_tokens(
    manager: PolyprobeManager,
) -> None:
    """Keep distinct UD tokens and dependencies when they share a Qwen3 token."""
    dataset_source = UDDependencyCausalDatasetSource(
        manager.lm_encoder,
        47,
        {"location": str(UD_ROOT)},
    )
    test_dpl = dataset_source.get_test_dataset(
        "chinese_shared_lm_token", 1, ["nsubj", "obj", "punct"], set()
    )

    assert len(test_dpl.pieces) == 1
    assert test_dpl.lm_name == "Qwen/Qwen3-4B"
    piece = test_dpl.pieces[0]
    assert piece.text == "我喜欢狗。"
    assert piece.identifier == "chinese-shared-lm-token"
    # Qwen3: [我喜欢, 狗, 。]; UD: [我, 喜欢, 狗, 。].
    assert piece.lm_offsets == [(0, 3), (3, 4), (4, 5)]
    assert piece.training_tokens == {
        0: MatchedTrainingToken(
            idx=0, training_offsets=(0, 1), matching_lm_token_idxs=[0]
        ),
        1: MatchedTrainingToken(
            idx=1, training_offsets=(1, 3), matching_lm_token_idxs=[0]
        ),
        2: MatchedTrainingToken(
            idx=2, training_offsets=(3, 4), matching_lm_token_idxs=[1]
        ),
        3: MatchedTrainingToken(
            idx=3, training_offsets=(4, 5), matching_lm_token_idxs=[2]
        ),
    }
    # The nsubj relation must survive even though both ends share LM index 0.
    assert piece.training_labels == {
        TrainingLabel(name="nsubj", training_token_idxs=(0, 1), order=(0, 1)),
        TrainingLabel(name="obj", training_token_idxs=(1, 2), order=(1, 0)),
        TrainingLabel(name="punct", training_token_idxs=(1, 3), order=(1, 0)),
    }
    assert test_dpl.assigned_training_labels_and_orders == {
        ("nsubj", (0, 1)),
        ("obj", (1, 0)),
        ("punct", (1, 0)),
    }


def test_pieces_without_requested_labels_are_retained(
    manager: PolyprobeManager,
) -> None:
    result = _source(manager).get_test_dataset("unlabelled", 1, ["obj"], set())

    assert len(result.pieces) == 1
    assert result.pieces[0].identifier == "unlabelled"
    assert result.pieces[0].training_tokens
    assert result.pieces[0].training_labels == set()
    assert result.assigned_training_labels_and_orders == set()


@pytest.mark.parametrize("available_split", ["test", "train"])
def test_rejected_sentences_are_not_replaced(
    manager: PolyprobeManager, tmp_path: Path, available_split: str
) -> None:
    # A test file exercises separate-file sampling; a train file alone exercises
    # pooled sampling because the requested test file is missing.
    order = list(range(4))
    Random(47).shuffle(order)
    spare_id = order[3]
    repository = tmp_path / "synthetic"
    repository.mkdir()
    copyfile(
        UD_ROOT / "conversion_failures" / "sample-ud-test.conllu",
        repository / f"sample-ud-{available_split}.conllu",
    )
    result = _source(manager, tmp_path).get_test_dataset(
        "synthetic", 3, ["nsubj"], set()
    )

    assert [piece.identifier for piece in result.pieces] == [str(i) for i in order[1:3]]
    assert str(spare_id) not in {piece.identifier for piece in result.pieces}
    assert all(piece.training_labels for piece in result.pieces)
    assert result.assigned_training_labels_and_orders == {("nsubj", (0, 1))}


def test_all_sampled_sentences_rejected_raises(
    manager: PolyprobeManager,
) -> None:
    with pytest.raises(ValueError, match="No test document pieces extracted"):
        _source(manager).get_test_dataset("all_rejected", 1, ["nsubj"], set())


def test_pooled_splits_are_reproducible_and_disjoint(
    manager: PolyprobeManager,
) -> None:
    # No dev/test files: all three requested splits must be sampled from this pool.
    source = _source(manager)
    first = source.get_dataset("pooled_sampling", 3, 2, 2, ["nsubj"], set())
    second = source.get_dataset("pooled_sampling", 3, 2, 2, ["nsubj"], set())
    selected: set[str] = set()
    for first_split, second_split, size in zip(first, second, (3, 2, 2)):
        assert first_split is not None
        assert second_split is not None
        identifiers = [piece.identifier for piece in first_split.pieces]
        assert len(identifiers) == size
        assert identifiers == [piece.identifier for piece in second_split.pieces]
        assert selected.isdisjoint(identifiers)
        selected.update(identifiers)
    assert len(selected) == 7


@pytest.mark.parametrize("pooled", [False, True])
def test_length_filter_precedes_sampling_and_counts_all_conllu_entries(
    manager: PolyprobeManager, pooled: bool
) -> None:
    # Three syntactic tokens, one multiword entry and one empty node = five
    # records. The ordinary sentence has three records and is eligible at 4.
    path = UD_ROOT / "record_counts" / "sample-ud-train.conllu"
    source = _source(manager, max_tokens=4)
    if pooled:
        sampled, dev, test = source._get_sentences_from_combined_files(
            [path], (1, 0, 0)
        )
        assert dev is None
        assert test is None
    else:
        sampled = source._get_sentences_from_separate_files([path], 1)
    assert sampled is not None
    assert [sentence.metadata["sent_id"] for sentence in sampled] == ["eligible"]

    # At the exact five-record boundary, both sentences must remain eligible.
    source = _source(manager, max_tokens=5)
    if pooled:
        sampled, _, _ = source._get_sentences_from_combined_files([path], (2, 0, 0))
    else:
        sampled = source._get_sentences_from_separate_files([path], 2)
    assert sampled is not None
    assert {sentence.metadata["sent_id"] for sentence in sampled} == {
        "extended",
        "eligible",
    }


def test_dependency_within_merged_multiword_token_is_discarded(
    manager: PolyprobeManager,
) -> None:
    # "du" differs from "de" + "le", so UD IDs 1 and 2 merge into training
    # token 0. The internal det edge disappears; the external case edge survives.
    result = _source(manager).get_test_dataset(
        "merged_dependency", 1, ["case", "det"], set()
    )
    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.training_tokens is not None
    assert set(piece.training_tokens) == {0, 1}
    assert piece.training_tokens[0].training_offsets == (0, 2)
    assert piece.training_tokens[1].training_offsets == (3, 7)
    assert piece.training_labels == {
        TrainingLabel(name="case", training_token_idxs=(0, 1), order=(0, 1))
    }
    assert result.assigned_training_labels_and_orders == {("case", (0, 1))}


@pytest.mark.parametrize("use_enhanced_ud", [False, True])
def test_enhanced_ud(manager: PolyprobeManager, use_enhanced_ud: bool) -> None:
    result = _source(manager, use_enhanced_ud=use_enhanced_ud).get_test_dataset(
        "enhanced", 1, ["nsubj"], set()
    )
    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.training_tokens is not None
    assert set(piece.training_tokens) == {0, 1, 2, 3, 4, 5}
    assert piece.training_tokens[0].training_offsets == (0, 2)
    assert piece.training_tokens[1].training_offsets == (3, 10)
    if use_enhanced_ud:
        assert piece.training_labels == {
            TrainingLabel(name="nsubj", training_token_idxs=(0, 1), order=(0, 1)),
            TrainingLabel(name="nsubj", training_token_idxs=(0, 3), order=(0, 1)),
        }
    else:
        assert piece.training_labels == {
            TrainingLabel(name="nsubj", training_token_idxs=(0, 1), order=(0, 1))
        }
    assert result.assigned_training_labels_and_orders == {("nsubj", (0, 1))}


def test_enhanced_missing_deps_retains_unlabelled_piece(
    manager: PolyprobeManager,
) -> None:
    result = _source(manager, use_enhanced_ud=True).get_test_dataset(
        "unlabelled", 1, ["nsubj"], set()
    )

    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.identifier == "unlabelled"
    assert piece.training_tokens is not None
    assert set(piece.training_tokens) == {0, 1, 2}
    # Missing DEPS must neither crash nor fall back to the basic nsubj.
    assert piece.training_labels == set()
    assert result.assigned_training_labels_and_orders == set()


def test_enhanced_merged_internal_edge_does_not_skip_later_edges(
    manager: PolyprobeManager,
) -> None:
    result = _source(manager, use_enhanced_ud=True).get_test_dataset(
        "enhanced_merged_dependency", 1, ["case", "det"], set()
    )

    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.training_tokens is not None
    assert set(piece.training_tokens) == {0, 1}
    assert piece.training_tokens[0].training_offsets == (0, 2)
    assert piece.training_tokens[1].training_offsets == (3, 7)
    # Token 2's internal det edge is discarded, but its external one survives.
    assert piece.training_labels == {
        TrainingLabel(name="case", training_token_idxs=(0, 1), order=(0, 1)),
        TrainingLabel(name="det", training_token_idxs=(0, 1), order=(0, 1)),
    }
    assert result.assigned_training_labels_and_orders == {
        ("case", (0, 1)),
        ("det", (0, 1)),
    }


def test_enhanced_empty_node_edges_are_discarded(
    manager: PolyprobeManager,
) -> None:
    result = _source(manager, use_enhanced_ud=True).get_test_dataset(
        "enhanced_empty_nodes", 1, ["nsubj", "obj", "conj", "cc", "orphan"], set()
    )

    assert len(result.pieces) == 1
    piece = result.pieces[0]
    assert piece.training_tokens is not None
    # The empty verb creates no training token.
    assert set(piece.training_tokens) == set(range(6))
    assert piece.training_tokens[4].training_offsets == (21, 25)
    assert piece.training_tokens[5].training_offsets == (26, 29)
    # Keep surface edges; discard edges to/from the empty verb.
    # Basic conj/orphan edges must not leak into enhanced mode.
    assert piece.training_labels == {
        TrainingLabel(name="nsubj", training_token_idxs=(0, 1), order=(0, 1)),
        TrainingLabel(name="obj", training_token_idxs=(1, 2), order=(1, 0)),
    }
    assert result.assigned_training_labels_and_orders == {
        ("nsubj", (0, 1)),
        ("obj", (1, 0)),
    }


@pytest.mark.parametrize(
    "available_splits",
    [("test",), ("train", "test"), ("dev", "test"), ("train",)],
)
def test_later_evaluation_rejects_a_treebank_used_for_pooled_training(
    manager: PolyprobeManager, tmp_path: Path, available_splits: tuple[str, ...]
) -> None:
    repository = tmp_path / "synthetic"
    repository.mkdir()
    for split in available_splits:
        copyfile(
            UD_ROOT / "pooled_sampling" / "sample-ud-train.conllu",
            repository / f"sample-ud-{split}.conllu",
        )
    source = _source(manager, tmp_path)
    config = TrainingDatasetSourceConfig(
        dataset_identifiers=[repository.name],
        labels=["nsubj"],
        num_train_sentences_per_dataset=2,
        num_dev_sentences_per_dataset=1,
        num_test_sentences_per_dataset=1,
    )
    splits = source.get_document_piece_splits(config)
    assert len(splits.test) == 1
    with pytest.raises(ValueError, match="trained using synthetic"):
        source.get_test_dataset(
            repository.name, 1, config.labels, config.get_dataset_descriptions()
        )


@pytest.mark.parametrize(
    "repository, training_source, training_repository",
    [
        ("all_splits", "UDDependencyCausalDatasetSource", "all_splits"),
        ("two_splits", "UDDependencyCausalDatasetSource", "different_treebank"),
        ("two_splits", "DifferentSource", "two_splits"),
    ],
)
def test_evaluation_allows_official_test_or_distinct_training_dataset(
    manager: PolyprobeManager,
    repository: str,
    training_source: str,
    training_repository: str,
) -> None:
    result = _source(manager).get_test_dataset(
        repository, 1, ["nsubj"], {(training_source, training_repository)}
    )
    assert len(result) == 1
    assert "test" in result.pieces[0].identifier
