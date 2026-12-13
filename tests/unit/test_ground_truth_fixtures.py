"""
Data-integrity guards for the annotated ground-truth fixtures.

The reference AON diagram draws its bottom row right-to-left:

    O -> P -> Q -> R -> S -> T -> U -> V   (arrows point left)

so on the image the letters read, left to right:

    V, U, T, S, R, Q, P, O

An earlier revision of both fixtures listed the bottom row in the
opposite order (``O`` at the left edge).  That single reversal made the
benchmark pair every detected node with the mirrored gold node, which
inflated dependency precision to 1.0 while the pipeline's real edges
pointed the wrong way.  These tests pin the visually verified layout so
the same reversal cannot silently return.

They are pure data checks: no CV, no OCR, no CPM.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GT_1 = REPO_ROOT / "tests" / "test_data" / "ground_truth" / "1.json"
GOLD_REFERENCE = (
    REPO_ROOT
    / "tests"
    / "test_data"
    / "reference_diagrams"
    / "reference_aon_expected.json"
)

BOTTOM_ROW_LEFT_TO_RIGHT = ["V", "U", "T", "S", "R", "Q", "P", "O"]
BOTTOM_ROW_DURATIONS = [1, 1, 2, 1, 2, 3, 4, 3]
BOTTOM_ROW_CHAIN = [
    ("O", "P"),
    ("P", "Q"),
    ("Q", "R"),
    ("R", "S"),
    ("S", "T"),
    ("T", "U"),
    ("U", "V"),
]


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _bottom_row(activities: list[dict]) -> list[dict]:
    return [a for a in activities if a["bbox"][1] > 480]


def test_ground_truth_bottom_row_matches_drawn_letters() -> None:
    gt = _load(GT_1)
    row = sorted(_bottom_row(gt["activities"]), key=lambda a: a["bbox"][0])

    assert [a["id"] for a in row] == BOTTOM_ROW_LEFT_TO_RIGHT
    assert [a["duration"] for a in row] == BOTTOM_ROW_DURATIONS


def test_ground_truth_positions_sit_inside_their_boxes() -> None:
    gt = _load(GT_1)
    for act in gt["activities"]:
        x, y, w, h = act["bbox"]
        px, py = act["position"]
        assert x <= px <= x + w, f"{act['id']} x outside bbox"
        assert y <= py <= y + h, f"{act['id']} y outside bbox"


def test_ground_truth_bottom_row_chain_runs_right_to_left() -> None:
    gt = _load(GT_1)
    edges = {(d["source"], d["target"]) for d in gt["dependencies"]}
    for source, target in BOTTOM_ROW_CHAIN:
        assert (source, target) in edges

    ids = {a["id"] for a in gt["activities"]}
    for dep in gt["dependencies"]:
        assert dep["source"] in ids and dep["target"] in ids


def test_reference_fixture_agrees_with_ground_truth() -> None:
    gt = _load(GT_1)
    gold = _load(GOLD_REFERENCE)

    gt_row = sorted(_bottom_row(gt["activities"]), key=lambda a: a["bbox"][0])
    gold_positions = {a["id"]: tuple(a["position"]) for a in gold["activities"]}
    gold_durations = {a["id"]: a["duration"] for a in gold["activities"]}

    # Same id order across the row, and the same durations per id.
    assert [a["id"] for a in gt_row] == BOTTOM_ROW_LEFT_TO_RIGHT
    assert [gold_durations[a["id"]] for a in gt_row] == BOTTOM_ROW_DURATIONS

    # The gold fixture stores a box anchor; the GT fixture stores the
    # centre.  Both must still order the row identically by x.
    gold_bottom = {
        gid: pos for gid, pos in gold_positions.items() if pos[1] > 480
    }
    gold_order = sorted(gold_bottom, key=lambda gid: gold_bottom[gid][0])
    assert gold_order == BOTTOM_ROW_LEFT_TO_RIGHT
