# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from polyprobe.activations import ActivationStore
from polyprobe.document import DocumentPiece, DocumentPieceList
from polyprobe.index_tuple_selectors.index_tuple_selector import IndexTupleSelector
from polyprobe.inferrer import (
    Finding,
    MergedFinding,
    PolyprobeInferrer,
    _conflate_subwords,
    _merge_findings,
    _strictest_met_threshold,
)
from polyprobe.manager import PolyprobeManager
from polyprobe.model import PolyprobeLabelModel
from polyprobe.poolers.pooler import Pooler
from polyprobe.probes.probe import Probe


def _assert_planted_nsubj_finding(
    findings: list[MergedFinding],
    piece: DocumentPiece,
    strictest_met_threshold: int = 5,
) -> None:
    assert len(findings) == 1
    finding = findings[0]
    assert finding.label == "nsubj"
    assert finding.order == (0, 1)
    assert finding.piece is piece
    assert finding.activation_tuples == [(2, 2), (5, 5)]
    assert finding.strictest_met_threshold == strictest_met_threshold
    assert str(finding) == (
        "nsubj: rif (8: 11) -> ed (20: 22) "
        f"(strictest met threshold: {strictest_met_threshold}%)"
    )


@pytest.mark.model
@pytest.mark.parametrize("threshold", [5, None], ids=["recall-5", "best-f1"])
def test_analyze_label_model_finds_planted_pair(
    inferrer: PolyprobeInferrer,
    english_nonsense: DocumentPieceList,
    english_nonsense_activations: ActivationStore,
    threshold: int | None,
) -> None:
    piece = english_nonsense.pieces[0]
    label_model = inferrer.label_models[0]
    findings = inferrer._analyze_label_model(
        piece,
        english_nonsense_activations,
        label_model,
        inferrer.label_model_probes[0],
        inferrer.label_model_poolers[0],
        inferrer.label_model_index_tuple_selectors[0],
        threshold,
    )
    assert findings == [Finding(index_tuple=(2, 5), strictest_met_threshold=5)]
    # Preserve the original explicit analyze-label-model -> merge path as well
    # as the public analyze() coverage below.
    merged = _merge_findings(
        findings, label_model.label, label_model.order, piece, False, []
    )
    _assert_planted_nsubj_finding(merged, piece)


@pytest.mark.model
@pytest.mark.parametrize("threshold", [5, None], ids=["recall-5", "best-f1"])
def test_analyze_finds_planted_pair(
    inferrer: PolyprobeInferrer,
    english_nonsense: DocumentPieceList,
    threshold: int | None,
) -> None:
    # This uses the real encoder and thresholds computed by the real evaluator.
    piece = english_nonsense.pieces[0]
    _assert_planted_nsubj_finding(
        inferrer.analyze(
            piece,
            {"nsubj": threshold} if threshold is not None else None,
        ),
        piece,
    )


@pytest.mark.model
@pytest.mark.parametrize("threshold", [0, 24])
def test_analyze_rejects_unavailable_threshold(
    inferrer: PolyprobeInferrer,
    english_nonsense: DocumentPieceList,
    threshold: int,
) -> None:
    with pytest.raises(
        ValueError, match=f"Percent threshold {threshold} is not available"
    ):
        inferrer.analyze(english_nonsense.pieces[0], {"nsubj": threshold})


@pytest.mark.model
@pytest.mark.parametrize("threshold", [5, None], ids=["recall-5", "best-f1"])
def test_analyze_distinguishes_explicit_and_best_f1_thresholds(
    inferrer: PolyprobeInferrer,
    english_nonsense: DocumentPieceList,
    threshold: int | None,
) -> None:
    # The original scenario gives both modes the same cutoff. Make just the 5%
    # cutoff unreachable so selecting the wrong branch changes the result.
    # inferrer is function-scoped and owns a copied model/evaluation.
    evaluation = inferrer.label_models[0].test_evaluation
    evaluation.threshold_by_recall_percent[5] = float("inf")
    piece = english_nonsense.pieces[0]
    findings = inferrer.analyze(
        piece,
        {"nsubj": threshold} if threshold is not None else None,
    )
    if threshold is None:
        # The next strictest available cutoff is now 10%.
        _assert_planted_nsubj_finding(findings, piece, strictest_met_threshold=10)
    else:
        assert findings == []


@pytest.mark.parametrize(
    ("logit", "expected"),
    [(10.0, 5), (5.0, 50), (0.0, 100), (7.0, 50), (20.0, 5)],
    ids=["equals-strictest", "equals-middle", "equals-loosest", "between", "above-all"],
)
def test_strictest_met_threshold_uses_lowest_met_percentage(
    logit: float, expected: int
) -> None:
    # Deliberately insert the percentages out of order.
    assert _strictest_met_threshold(logit, {100: 0.0, 5: 10.0, 50: 5.0}) == expected


@pytest.mark.parametrize("thresholds", [{5: 10.0, 100: 0.0}, {}])
def test_strictest_met_threshold_rejects_no_matching_cutoff(
    thresholds: dict[int, float],
) -> None:
    with pytest.raises(ValueError, match="did not meet any threshold"):
        _strictest_met_threshold(-1.0, thresholds)


def test_merge_findings_preserves_metadata_and_strictest_threshold(
    english_nonsense: DocumentPieceList,
) -> None:
    piece = english_nonsense.pieces[0]
    findings = [
        Finding(index_tuple=(1, 5), strictest_met_threshold=75),
        Finding(index_tuple=(2, 5), strictest_met_threshold=10),
        Finding(index_tuple=(3, 5), strictest_met_threshold=50),
    ]
    merged = _merge_findings(findings, "nsubj", (0, 1), piece, True, None)
    assert len(merged) == 1
    assert merged[0].activation_tuples == [(1, 3), (5, 5)]
    assert merged[0].strictest_met_threshold == 10
    assert merged[0].label == "nsubj"
    assert merged[0].order == (0, 1)
    assert merged[0].piece is piece


def test_merge_findings_rejects_mixed_arities(
    english_nonsense: DocumentPieceList,
) -> None:
    findings = [
        Finding(index_tuple=(1, 2), strictest_met_threshold=25),
        Finding(index_tuple=(2, 3, 4), strictest_met_threshold=25),
    ]
    with pytest.raises(ValueError, match="Expected all findings to have arity 2"):
        _merge_findings(
            findings, "nsubj", (0, 1), english_nonsense.pieces[0], True, None
        )


@pytest.mark.parametrize(
    ("findings", "expected"),
    [
        pytest.param(
            [Finding(index_tuple=(1, 2), strictest_met_threshold=25)],
            [(1, 2)],
            id="single-subword-pair",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(2, 3), strictest_met_threshold=25),
                Finding(index_tuple=(3, 4), strictest_met_threshold=25),
            ],
            [(1, 4)],
            id="adjacent-subword-pairs-conflate",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(4, 5), strictest_met_threshold=25),
            ],
            [(1, 2), (4, 5)],
            id="separate-words-do-not-conflate",
        ),
        pytest.param(
            [
                Finding(index_tuple=(3, 4), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(2, 3), strictest_met_threshold=25),
            ],
            [(1, 4)],
            id="order-independent",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 3), strictest_met_threshold=25),
            ],
            [],
            id="non-adjacent-pair-ignored",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(2, 4), strictest_met_threshold=25),
                Finding(index_tuple=(4, 5), strictest_met_threshold=25),
            ],
            [(1, 2), (4, 5)],
            id="invalid-pairs-ignored",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
            ],
            [(1, 2)],
            id="duplicate-pairs-conflate",
        ),
        pytest.param(
            [],
            [],
            id="empty-findings",
        ),
    ],
)
def test_conflate_subwords(
    findings: list[Finding], expected: list[tuple[int, int]]
) -> None:
    assert _conflate_subwords(findings) == expected


def test_conflate_subwords_rejects_non_binary_findings() -> None:
    findings = [
        Finding(index_tuple=(1, 2, 3), strictest_met_threshold=25),
    ]

    with pytest.raises(ValueError, match="Subword index tuples must have arity 2"):
        _conflate_subwords(findings)


@pytest.mark.parametrize(
    ("findings", "merge_adjacent_findings", "word_activation_tuples", "expected"),
    [
        pytest.param(
            [Finding(index_tuple=(4, 1), strictest_met_threshold=25)],
            True,
            None,
            [[(4, 4), (1, 1)]],
            id="single-point-2d",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1,), strictest_met_threshold=25),
                Finding(index_tuple=(2,), strictest_met_threshold=25),
                Finding(index_tuple=(3,), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(1, 3)]],
            id="adjacent-1d-points-merge",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1,), strictest_met_threshold=25),
                Finding(index_tuple=(2,), strictest_met_threshold=25),
                Finding(index_tuple=(3,), strictest_met_threshold=25),
            ],
            False,
            None,
            [[(1, 1)], [(2, 2)], [(3, 3)]],
            id="merge_adjacent_findings-is-false",
        ),
        pytest.param(
            [
                Finding(index_tuple=(4, 1), strictest_met_threshold=25),
                Finding(index_tuple=(6, 2), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(4, 4), (1, 1)], [(6, 6), (2, 2)]],
            id="non-adjacent-2d-points-do-not-merge",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 2, 3), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2, 4), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(1, 1), (2, 2), (3, 4)]],
            id="adjacent-3d-points-merge-along-one-dimension",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 1, 3), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2, 3), strictest_met_threshold=25),
                Finding(index_tuple=(2, 1, 3), strictest_met_threshold=25),
                Finding(index_tuple=(2, 2, 3), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(1, 2), (1, 2), (3, 3)]],
            id="adjacent-3d-points-merge-across-two-dimensions",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 1, 1), strictest_met_threshold=25),
                Finding(index_tuple=(1, 1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2, 1), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2, 2), strictest_met_threshold=25),
                Finding(index_tuple=(2, 1, 1), strictest_met_threshold=25),
                Finding(index_tuple=(2, 1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(2, 2, 1), strictest_met_threshold=25),
                Finding(index_tuple=(2, 2, 2), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(1, 2), (1, 2), (1, 2)]],
            id="adjacent-3d-points-merge-across-three-dimensions",
        ),
        pytest.param(
            [
                Finding(index_tuple=(1, 1), strictest_met_threshold=25),
                Finding(index_tuple=(1, 2), strictest_met_threshold=25),
                Finding(index_tuple=(2, 1), strictest_met_threshold=25),
                Finding(index_tuple=(2, 2), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(1, 2), (1, 2)]],
            id="complete-rectangle-merges",
        ),
        pytest.param(
            [
                Finding(index_tuple=(3, 1), strictest_met_threshold=25),
                Finding(index_tuple=(1, 1), strictest_met_threshold=25),
                Finding(index_tuple=(2, 1), strictest_met_threshold=25),
            ],
            True,
            None,
            [[(1, 3), (1, 1)]],
            id="order-independent",
        ),
        pytest.param(
            [],
            True,
            None,
            [],
            id="empty-findings",
        ),
        # Subword expansion cases.
        pytest.param(
            [
                Finding(index_tuple=(2, 6), strictest_met_threshold=25),
            ],
            True,
            [(1, 3)],
            [[(1, 3), (6, 6)]],
            id="subword-expanded-to-containing-word",
        ),
        pytest.param(
            [
                Finding(index_tuple=(2, 6), strictest_met_threshold=25),
            ],
            False,
            [(1, 3)],
            [[(1, 3), (6, 6)]],
            id="merge_adjacent_findings-has-no-effect-on-subword-expansion",
        ),
        pytest.param(
            [
                Finding(index_tuple=(3, 6), strictest_met_threshold=25),
            ],
            True,
            [(1, 3)],
            [[(1, 3), (6, 6)]],
            id="subword-expansion-overlap-is-end-inclusive",
        ),
        pytest.param(
            [
                Finding(index_tuple=(2, 6), strictest_met_threshold=25),
            ],
            True,
            [(1, 3), (5, 7)],
            [[(1, 3), (5, 7)]],
            id="different-dimensions-expand-to-different-words",
        ),
        pytest.param(
            [
                Finding(index_tuple=(2, 3), strictest_met_threshold=25),
            ],
            True,
            [(1, 4)],
            [[(2, 2), (3, 3)]],
            id="dimensions-in-same-word-do-not-expand",
        ),
        pytest.param(
            [
                Finding(index_tuple=(2, 6), strictest_met_threshold=25),
                Finding(index_tuple=(3, 6), strictest_met_threshold=25),
            ],
            True,
            [(1, 4)],
            [[(1, 4), (6, 6)]],
            id="merged-activation-expanded-to-containing-word",
        ),
        pytest.param(
            [
                Finding(index_tuple=(2,), strictest_met_threshold=25),
            ],
            True,
            [(1, 3)],
            [[(1, 3)]],
            id="single-dimension-expanded-to-containing-word",
        ),
    ],
)
def test_merge_findings(
    findings: list[Finding],
    merge_adjacent_findings: bool,
    word_activation_tuples: list[tuple[int, int]] | None,
    expected: list[list[tuple[int, int]]],
    english_nonsense: DocumentPieceList,
) -> None:
    # Supply a real piece and an order matching the parametrized arity.
    arity = len(findings[0].index_tuple) if findings else 2
    result = _merge_findings(
        findings,
        "",
        tuple(range(arity)),
        english_nonsense.pieces[0],
        merge_adjacent_findings,
        word_activation_tuples,
    )
    result_lm_offset_tuples = [cf.activation_tuples for cf in result]
    result_lm_offset_tuples.sort()
    assert result_lm_offset_tuples == expected


@pytest.mark.parametrize(
    "order, expected_relation",
    [
        ((0, 1), "rif (8: 11) -> ed (20: 22)"),
        ((1, 0), "ed (20: 22) -> rif (8: 11)"),
    ],
)
def test_merge_findings_preserves_coordinates_and_renders_relationship_order(
    english_nonsense: DocumentPieceList,
    order: tuple[int, ...],
    expected_relation: str,
) -> None:
    piece = english_nonsense.pieces[0]
    result = _merge_findings(
        findings=[Finding(index_tuple=(2, 5), strictest_met_threshold=25)],
        label="nsubj",
        order=order,
        piece=piece,
        merge_adjacent_findings=False,
        word_activation_tuples=None,
    )

    assert len(result) == 1
    finding = result[0]
    assert finding.order == order
    assert finding.activation_tuples == [(2, 2), (5, 5)]
    assert finding.piece is piece
    assert str(finding) == (
        f"nsubj: {expected_relation} (strictest met threshold: 25%)"
    )


@pytest.mark.model
@pytest.mark.parametrize(
    "lm_offset_tuples, representation",
    [
        (
            [(0, 0), (1, 1)],
            "test: <special char> (0: 0) -> The (0: 3) (strictest met threshold: 12%)",
        ),
        (
            [(0, 0), (0, 0)],
            "test: <special char> (0: 0) -> <special char> (0: 0) (strictest met threshold: 12%)",
        ),
        (
            [(1, 1), (2, 2)],
            "test: The (0: 3) ->  dog (3: 7) (strictest met threshold: 12%)",
        ),
        (
            [(0, 1), (2, 2)],
            "test: <special char> The (0: 3) ->  dog (3: 7) (strictest met threshold: 12%)",
        ),
    ],
)
def test_special_characters(
    lm_offset_tuples: list[tuple[int, int]],
    representation: str,
) -> None:
    manager = PolyprobeManager("facebook/opt-125m")
    piece = manager.lm_encoder.create_document_piece("The dog chased the cat.", "")
    mf = MergedFinding("test", (0, 1), piece, lm_offset_tuples, 12)
    assert str(mf) == representation


@pytest.mark.model
def test_analyze_applies_threshold_override_only_to_specified_labels(
    inferrer: PolyprobeInferrer,
    english_nonsense: DocumentPieceList,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    piece = english_nonsense.pieces[0]

    # Give the inferrer a second label model without needing a second trained
    # probe: _analyze_label_model is mocked below, so only label and order
    # are relevant here.
    nsubj_label_model = inferrer.label_models[0]

    class DummyLabelModel:
        label = "obj"
        order = (0, 1)

    inferrer.label_models = [nsubj_label_model, DummyLabelModel()]  # type: ignore[list-item]

    # analyze() indexes these in parallel with label_models.
    inferrer.label_model_probes = [
        inferrer.label_model_probes[0],
        inferrer.label_model_probes[0],
    ]
    inferrer.label_model_poolers = [
        inferrer.label_model_poolers[0],
        inferrer.label_model_poolers[0],
    ]
    inferrer.label_model_index_tuple_selectors = [
        inferrer.label_model_index_tuple_selectors[0],
        inferrer.label_model_index_tuple_selectors[0],
    ]

    received_thresholds: dict[str, int | None] = {}

    def fake_analyze_label_model(
        piece: DocumentPiece,
        activation_container: ActivationStore,
        label_model: PolyprobeLabelModel,
        probe: Probe,
        pooler: Pooler,
        index_tuple_selector: IndexTupleSelector,
        percent_threshold: int | None,
    ) -> list[Finding]:
        received_thresholds[label_model.label] = percent_threshold
        return []

    monkeypatch.setattr(
        inferrer,
        "_analyze_label_model",
        fake_analyze_label_model,
    )

    inferrer.analyze(piece, {"nsubj": 30})

    assert received_thresholds == {
        "nsubj": 30,
        "obj": None,
    }


def test_merge_findings_deduplicates_multiple_subword_expansions(
    english_nonsense: DocumentPieceList,
) -> None:
    findings = [
        Finding(index_tuple=(1, 6), strictest_met_threshold=95),
        Finding(index_tuple=(2, 6), strictest_met_threshold=85),
        Finding(index_tuple=(8, 12), strictest_met_threshold=75),
        Finding(index_tuple=(9, 12), strictest_met_threshold=60),
    ]

    result = _merge_findings(
        findings=findings,
        label="nsubj",
        order=(0, 1),
        piece=english_nonsense.pieces[0],
        merge_adjacent_findings=False,
        word_activation_tuples=[(1, 3), (8, 10)],
    )

    assert len(result) == 2
    assert result[0].activation_tuples == [(1, 3), (6, 6)]
    assert result[0].strictest_met_threshold == 85
    assert result[1].activation_tuples == [(8, 10), (12, 12)]
    assert result[1].strictest_met_threshold == 60


def test_merge_findings_deduplicates_and_keeps_strictest_threshold(
    english_nonsense: DocumentPieceList,
) -> None:
    findings = [
        Finding(index_tuple=(1, 6), strictest_met_threshold=95),
        Finding(index_tuple=(2, 6), strictest_met_threshold=90),
        Finding(index_tuple=(3, 6), strictest_met_threshold=85),
    ]

    result = _merge_findings(
        findings=findings,
        label="nsubj",
        order=(0, 1),
        piece=english_nonsense.pieces[0],
        merge_adjacent_findings=False,
        word_activation_tuples=[(1, 3)],
    )

    assert len(result) == 1
    assert result[0].activation_tuples == [(1, 3), (6, 6)]
    assert result[0].strictest_met_threshold == 85


@pytest.mark.model
def test_analyze_rejects_threshold_override_for_unknown_label(
    inferrer: PolyprobeInferrer,
    english_nonsense: DocumentPieceList,
) -> None:
    with pytest.raises(
        ValueError,
        match="unsupported label",
    ):
        inferrer.analyze(
            english_nonsense.pieces[0],
            {"not_a_label": 50},
        )
