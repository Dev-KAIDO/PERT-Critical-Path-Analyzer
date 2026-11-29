"""Consistency checks for the shipped ground-truth fixtures.

The fixtures under ``tests/test_data/ground_truth`` are hand-annotated and
feed the accuracy metrics, so an internal inconsistency silently distorts
every reported number.  These tests are cheap and deterministic: they read
the JSON only and never run the CV/OCR pipeline or the corpus images.

They were added after ``7.json`` was found to describe three node boxes one
row too high (G/H/I) and a misplaced W box: the annotation was internally
consistent, so only a check against the detected rectangles could expose
it.  That overlay stays a manual audit; what is enforceable here is that
counts, identifiers, edge endpoints and geometry stay coherent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pert_analyzer.benchmark.annotations import load_annotation

FIXTURES = sorted(
    (Path(__file__).resolve().parents[1] / "test_data" / "ground_truth").glob("*.json")
)

#: Fixtures whose activities are not annotated yet (dependencies only).
UNANNOTATED = {"2.json", "3.json", "4.json", "6.json"}


def _annotated():
    return [
        pytest.param(path, id=path.name)
        for path in FIXTURES
        if path.name not in UNANNOTATED
    ]


def test_fixtures_exist():
    assert FIXTURES, "no ground-truth fixtures found"


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_fixture_parses_and_declares_completeness(path):
    annotation = load_annotation(path)
    assert annotation.annotation_status == "COMPLETE"
    assert Path(annotation.image).stem == path.stem
    assert annotation.diagram_type in {"AON", "AOA"}


@pytest.mark.parametrize("path", _annotated())
def test_activity_ids_are_unique(path):
    ids = [activity.id for activity in load_annotation(path).activities]
    assert ids, "annotated fixture has no activities"
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_declared_counts_match_the_lists(path):
    annotation = load_annotation(path)
    if annotation.expected_activities is not None:
        assert annotation.expected_activities == len(annotation.activities)
    if annotation.expected_dependencies is not None:
        assert annotation.expected_dependencies == len(annotation.dependencies)


@pytest.mark.parametrize("path", _annotated())
def test_dependency_endpoints_reference_known_activities(path):
    annotation = load_annotation(path)
    known = {activity.id for activity in annotation.activities}
    unknown = [
        edge
        for edge in annotation.dependencies
        if edge[0] not in known or edge[1] not in known
    ]
    assert unknown == []


@pytest.mark.parametrize("path", _annotated())
def test_position_is_the_box_centre(path):
    for activity in load_annotation(path).activities:
        assert activity.position is not None, f"{activity.id} has no position"
        assert activity.bbox is not None, f"{activity.id} has no bbox"
        x, y, width, height = activity.bbox
        centre_x, centre_y = x + width / 2.0, y + height / 2.0
        assert activity.position[0] == pytest.approx(centre_x, abs=2.0)
        assert activity.position[1] == pytest.approx(centre_y, abs=2.0)


@pytest.mark.parametrize("path", _annotated())
def test_node_boxes_do_not_collide(path):
    activities = load_annotation(path).activities
    for i, first in enumerate(activities):
        for second in activities[i + 1 :]:
            ax, ay, aw, ah = first.bbox
            bx, by, bw, bh = second.bbox
            overlap_w = min(ax + aw, bx + bw) - max(ax, bx)
            overlap_h = min(ay + ah, by + bh) - max(ay, by)
            if overlap_w <= 0 or overlap_h <= 0:
                continue
            smaller = min(aw * ah, bw * bh)
            assert (overlap_w * overlap_h) / smaller <= 0.10, (
                f"{first.id} and {second.id} boxes overlap"
            )


def test_seven_jpeg_column_boxes_are_stacked_in_label_order():
    # G, H and I share one column; the original annotation shifted all three
    # up by a full row, so ordering plus disjointness pins the corrected
    # geometry without needing the image.
    annotation = load_annotation(
        Path(__file__).resolve().parents[1] / "test_data" / "ground_truth" / "7.json"
    )
    by_id = {activity.id: activity for activity in annotation.activities}
    tops = [by_id[label].bbox[1] for label in ("G", "H", "I")]
    bottoms = [by_id[label].bbox[1] + by_id[label].bbox[3] for label in ("G", "H", "I")]
    assert tops == sorted(tops)
    assert bottoms == sorted(bottoms)
    assert tops[1] >= bottoms[0] and tops[2] >= bottoms[1]
