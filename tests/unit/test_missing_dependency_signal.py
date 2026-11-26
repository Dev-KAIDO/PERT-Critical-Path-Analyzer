# -*- coding: utf-8 -*-
"""Unit tests for the Batch C missing-dependency visible signal (G2/G9).

Covers build_review_session's new behavior:
  - isolated activities (topology ISOLATED_NODE) become actionable
    one-sided pending dependency items (MISSING_DEPENDENCY reason);
  - no activity duplication and unique synthetic arrow ids;
  - analyzer review issues + promotion-gate rejected candidates are
    absorbed into session metadata (unified_issues);
  - pending missing items stay inert in apply_review_decisions while
    CHANGE_TARGET lets a reviewer add the missing edge; ACCEPT on a
    one-sided item resolves to no edge (warning, no crash);
  - session JSON roundtrip preserves the new items and metadata.

No real CV/OCR pipeline runs here; every fixture is a lightweight
duck object mirroring the production DTO shapes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pert_analyzer.cv.topology_validation import TopologyValidationReport
from pert_analyzer.cv.validated_dependency import (
    DependencyValidationReport,
    ValidatedDependency,
)
from pert_analyzer.pipeline.human_review import (
    ReviewStatus,
    apply_review_decisions,
    build_review_session,
)


def _activity(node: str, activity_id: str, duration: float = 2.0):
    """A CONFIRMED, fully con-fident (no review reasons) activity."""
    return SimpleNamespace(
        source_node_id=node,
        geometric_node_id=node,
        activity_id=activity_id,
        duration=duration,
        is_dummy=False,
        status=SimpleNamespace(value="CONFIRMED"),
        needs_review=False,
        semantic_status=None,
        confidence=0.9,
        label=activity_id,
        semantic_activity_id=None,
        evidence=[],
    )


def _make_result(
    activities,
    auto_edges=(("A", "C"),),
    isolated=(),
    review_issues=(),
    rejected=(),
):
    topology_report = TopologyValidationReport()
    topology_report.isolated_nodes = list(isolated)
    dep_report = DependencyValidationReport()
    dep_report.rejected_candidates = list(rejected)
    reconstruction = SimpleNamespace(
        activities=list(activities),
        dependencies=[
            SimpleNamespace(source_id=s, target_id=t) for s, t in auto_edges
        ],
        ambiguities=[],
        metadata={
            "topology_report": topology_report,
            "dependency_validation": dep_report,
        },
    )
    return SimpleNamespace(
        _reconstruction=reconstruction,
        review_issues=list(review_issues),
        image_metadata=SimpleNamespace(image_id="img_test"),
    )


_MISSING_ARROW_PREFIX = "missing_dep::"


def _missing_items(session):
    return [
        d
        for d in session.dependencies
        if (d.reason or "").startswith("MISSING_DEPENDENCY")
    ]


# ---------------------------------------------------------------------------
# Emission: isolated activities become one-sided pending items
# ---------------------------------------------------------------------------


def test_isolated_activities_become_one_pending_dependency_item_each():
    result = _make_result(
        activities=[
            _activity("nA", "A"),
            _activity("nC", "C"),
            _activity("nB", "B"),
        ],
        isolated=("B",),
    )
    session = build_review_session(result, source_image_id="x")
    missing = _missing_items(session)
    assert len(missing) == 1
    item = missing[0]
    assert item.status == ReviewStatus.PENDING
    assert item.arrow_id == _MISSING_ARROW_PREFIX + "nB"
    assert item.source_node_id == "nB"
    assert item.current_source_id == "B"
    assert item.current_target_id is None
    assert item.proposed_direction == "B -> ?"
    assert item.confidence == 0.0
    assert item.evidence[0].source == "topology_validation"


def test_synthetic_arrow_ids_are_unique_per_node():
    result = _make_result(
        activities=[
            _activity("nA", "A"),
            _activity("nC", "C"),
            _activity("nB", "B"),
            _activity("nG", "G"),
        ],
        isolated=("B", "G"),
    )
    session = build_review_session(result, source_image_id="x")
    ids = [item.arrow_id for item in _missing_items(session)]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert ids == [_MISSING_ARROW_PREFIX + id_ for id_ in ("nB", "nG")]


def test_isolated_signal_does_not_duplicate_activity_items():
    result = _make_result(
        activities=[
            _activity("nA", "A"),
            _activity("nC", "C"),
            _activity("nB", "B"),
        ],
        isolated=("B",),
    )
    session = build_review_session(result, source_image_id="x")
    # Confirmed activities produce no identity review item; the missing
    # dependency must not leak into the activities category either.
    assert session.activities == []


def test_isolated_id_without_activity_is_absorbed_not_emitted():
    result = _make_result(
        activities=[_activity("nA", "A"), _activity("nC", "C")],
        isolated=("GHOST",),
    )
    session = build_review_session(result, source_image_id="x")
    assert _missing_items(session) == []
    counts = session.metadata["unified_issues"]["counts"]
    assert counts.get("topology:ISOLATED_NODE") == 1


def test_unified_issues_metadata_absorbs_every_source():
    rejected = ValidatedDependency(
        source_id="", target_id="", arrow_id="arrow_x"
    )
    rejected.rejection_reasons = ["all_pairs_too_weak"]
    result = _make_result(
        activities=[_activity("nA", "A")],
        auto_edges=(),
        isolated=("A",),
        review_issues=[
            {"type": "UNCERTAIN_ACTIVITY_ID", "description": "d", "element_id": "nA"},
            {"type": "MISSING_DURATION", "description": "d2", "element_id": "nA"},
        ],
        rejected=(rejected,),
    )
    session = build_review_session(result, source_image_id="x")
    unified = session.metadata["unified_issues"]
    counts = unified["counts"]
    assert counts.get("analyzer:UNCERTAIN_ACTIVITY_ID") == 1
    assert counts.get("analyzer:MISSING_DURATION") == 1
    assert counts.get("topology:ISOLATED_NODE") == 1
    assert counts.get("rejected_dependency:promotion_gates_failed") == 1
    entries = unified["entries"]
    assert len(entries) == 4


# ---------------------------------------------------------------------------
# Apply semantics: inert by default, hand-recovery via decisions
# ---------------------------------------------------------------------------


def _apply(source_result, session):
    return apply_review_decisions(
        getattr(source_result, "_reconstruction", None), session
    )


def _edges(candidate):
    if candidate.graph is None:
        return None
    return {(d.source, d.target) for d in candidate.graph.dependencies}


def test_pending_missing_item_is_inert_in_apply():
    result = _make_result(
        activities=[
            _activity("nA", "A", duration=3.0),
            _activity("nC", "C", duration=1.0),
            _activity("nB", "B", duration=2.0),
        ],
        isolated=("B",),
    )
    session = build_review_session(result, source_image_id="x")
    candidate = _apply(result, session)
    assert _edges(candidate) == {("A", "C")}


def test_accept_on_one_sided_item_warns_and_adds_no_edge():
    result = _make_result(
        activities=[
            _activity("nA", "A", duration=3.0),
            _activity("nC", "C", duration=1.0),
            _activity("nB", "B", duration=2.0),
        ],
        isolated=("B",),
    )
    session = build_review_session(result, source_image_id="x")
    assert session.decide_dependency(_MISSING_ARROW_PREFIX + "nB", "ACCEPT") is True
    candidate = _apply(result, session)
    assert _edges(candidate) == {("A", "C")}
    warnings = candidate.metadata.get("warnings") or []
    assert any("could not be resolved" in w for w in warnings)


def test_change_target_on_missing_item_adds_the_edge():
    result = _make_result(
        activities=[
            _activity("nA", "A", duration=3.0),
            _activity("nC", "C", duration=1.0),
            _activity("nB", "B", duration=2.0),
        ],
        isolated=("B",),
    )
    session = build_review_session(result, source_image_id="x")
    assert (
        session.decide_dependency(
            _MISSING_ARROW_PREFIX + "nB",
            "CHANGE_TARGET",
            corrected_target_id="C",
        )
        is True
    )
    candidate = _apply(result, session)
    assert _edges(candidate) == {("A", "C"), ("B", "C")}


def test_reject_missing_item_dismisses_the_signal_with_no_effect():
    result = _make_result(
        activities=[
            _activity("nA", "A", duration=3.0),
            _activity("nC", "C", duration=1.0),
            _activity("nB", "B", duration=2.0),
        ],
        isolated=("B",),
    )
    session = build_review_session(result, source_image_id="x")
    assert session.decide_dependency(_MISSING_ARROW_PREFIX + "nB", "REJECT") is True
    candidate = _apply(result, session)
    assert _edges(candidate) == {("A", "C")}
    warnings = candidate.metadata.get("warnings") or []
    assert warnings == []


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_missing_item_and_metadata_roundtrip_through_json():
    result = _make_result(
        activities=[
            _activity("nA", "A"),
            _activity("nC", "C"),
            _activity("nB", "B"),
        ],
        isolated=("B",),
        review_issues=[
            {"type": "SHAPE_NO_TEXT", "description": "d", "element_id": "nC"},
        ],
    )
    session = build_review_session(result, source_image_id="x")
    revived = session.__class__.from_dict(session.to_dict())
    missing = _missing_items(revived)
    assert len(missing) == 1
    assert missing[0].arrow_id == _MISSING_ARROW_PREFIX + "nB"
    assert missing[0].current_source_id == "B"
    assert revived.metadata["unified_issues"]["counts"].get(
        "analyzer:SHAPE_NO_TEXT"
    ) == 1
