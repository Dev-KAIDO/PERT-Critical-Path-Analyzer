"""Batch B / G6: activity-identity hardening.

Covers the tight single-character ID zones, the confidence floor that keeps
low-confidence glyphs out of the candidate pool, the removal of ghost
multi-letter ids, and globally unique duplicate renaming.
"""

from __future__ import annotations

import numpy as np
import pytest

from pert_analyzer.core.models import BoundingBox
from pert_analyzer.cv.ocr_models import OCRTextRegion
from pert_analyzer.cv.reconstruction import ReconstructionEngine
from pert_analyzer.cv.reconstruction_models import (
    AmbiguityType,
    ReconstructedActivity,
    ReconstructedDiagram,
)
from pert_analyzer.cv.region_ocr import (
    NodeOCRResult,
    RegionOCRConfig,
    RegionOCRProcessor,
)


class _ScriptedEngine:
    """OCR engine that returns a fixed script for every call."""

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def recognize(self, image, config=None):
        self.calls += 1
        return [
            OCRTextRegion(
                text=text,
                confidence=conf,
                bounding_box=BoundingBox(x, y, w, h),
            )
            for text, conf, (x, y, w, h) in self.script
        ]


def _processor(script=None):
    return RegionOCRProcessor(_ScriptedEngine(script or []))


def _region(text, conf, metadata=None):
    return OCRTextRegion(
        text=text,
        confidence=conf,
        bounding_box=BoundingBox(0, 0, 10, 10),
        metadata=metadata or {},
    )


# =============================================================================
# Config
# =============================================================================


class TestZoneConfig:
    def test_defaults(self):
        cfg = RegionOCRConfig()
        assert cfg.id_zone_psm == 10
        assert cfg.id_zone_min_confidence == pytest.approx(0.55)
        assert cfg.header_zone_top < 0
        assert cfg.header_zone_bottom == 0.0
        assert cfg.body_zone_top >= 0
        assert cfg.id_zone_left < cfg.id_zone_right


# =============================================================================
# Zone cropping
# =============================================================================


class TestZoneCrop:
    def test_body_zone_is_a_narrow_centre_band(self):
        proc = _processor()
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        crop, bbox = proc._extract_zone_crop(
            image, BoundingBox(100, 100, 80, 50), 0.02, 0.45
        )
        assert crop is not None and bbox is not None
        assert bbox.x == 116
        assert bbox.y == 101
        assert bbox.width == 48
        assert bbox.height == 21

    def test_header_zone_reaches_above_the_box(self):
        proc = _processor()
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        _, bbox = proc._extract_zone_crop(
            image, BoundingBox(100, 100, 80, 50), -0.36, 0.0
        )
        assert bbox is not None
        assert bbox.y == 82
        assert bbox.y + bbox.height == 100

    def test_header_zone_clamps_to_image_top(self):
        proc = _processor()
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        crop, bbox = proc._extract_zone_crop(
            image, BoundingBox(100, 5, 80, 50), -0.36, 0.0
        )
        # y range 5 - 18 .. 5 collapses to an empty band.
        assert crop is None and bbox is None

    def test_too_small_zone_is_skipped(self):
        proc = _processor()
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        crop, bbox = proc._extract_zone_crop(
            image, BoundingBox(10, 10, 10, 10), 0.0, 0.45
        )
        assert crop is None and bbox is None


class TestDarkBand:
    def test_dark_header_is_accepted(self):
        proc = _processor()
        assert proc._is_dark_band(np.zeros((20, 40, 3), dtype=np.uint8))

    def test_white_area_is_not_a_header(self):
        proc = _processor()
        white = np.full((20, 40, 3), 255, dtype=np.uint8)
        assert not proc._is_dark_band(white)


# =============================================================================
# Zone OCR
# =============================================================================


class TestZoneOCR:
    def test_filters_to_single_letters_and_maps_boxes(self):
        script = [
            ("b", 0.90, (3, 4, 10, 12)),
            ("AB", 0.95, (0, 0, 5, 5)),
            ("7", 0.99, (0, 0, 5, 5)),
        ]
        proc = _processor(script)
        zone = np.zeros((40, 60, 3), dtype=np.uint8)
        regions = proc._run_id_zone_ocr(zone, BoundingBox(100, 200, 60, 40), "body")

        # One accepted glyph per representation (gray + otsu).
        assert len(regions) == 2
        assert {r.metadata["id_zone_variant"] for r in regions} == {"gray", "otsu"}
        for region in regions:
            assert region.text == "B"
            assert region.metadata["id_zone"] == "body"
            assert "id_zone_body" in region.source_engine
            assert region.bounding_box.x == pytest.approx(100.75)
            assert region.bounding_box.y == pytest.approx(201.0)

    def test_returns_nothing_without_a_zone_bbox(self):
        proc = _processor([("A", 0.9, (0, 0, 5, 5))])
        zone = np.zeros((40, 60, 3), dtype=np.uint8)
        assert proc._run_id_zone_ocr(zone, None, "header") == []


# =============================================================================
# Candidate confidence floor
# =============================================================================


class TestZoneConfidenceFloor:
    def test_low_confidence_zone_glyph_is_ignored(self):
        proc = _processor()
        result = NodeOCRResult(node_id="n1")
        result.id_zone_regions = [
            _region("A", 0.30, {"id_zone": "body"}),
        ]
        result.regions = [_region("B", 0.40)]
        proc._extract_activity_id_with_alternatives(result)
        assert result.best_activity_id == "B"

    def test_high_confidence_zone_glyph_wins(self):
        proc = _processor()
        result = NodeOCRResult(node_id="n1")
        result.id_zone_regions = [
            _region("A", 0.90, {"id_zone": "header"}),
        ]
        result.regions = [_region("B", 0.40)]
        proc._extract_activity_id_with_alternatives(result)
        assert result.best_activity_id == "A"

    def test_non_zone_reads_keep_old_floor(self):
        proc = _processor()
        result = NodeOCRResult(node_id="n1")
        result.regions = [_region("C", 0.20)]
        proc._extract_activity_id_with_alternatives(result)
        assert result.best_activity_id == "C"


class TestZoneRegionsStayOutOfNumerics:
    def test_zone_glyph_is_not_a_duration_candidate(self):
        # Single-char PSM often reads the letter "I" as the digit "1".
        # Zone reads must never become durations.
        proc = _processor()
        result = NodeOCRResult(node_id="n1")
        result.id_zone_regions = [_region("1", 0.95, {"id_zone": "body"})]
        result.regions = []
        proc._extract_numeric_candidates(result)
        assert result.numeric_candidates == []
        assert result.best_numeric is None

    def test_duration_sub_crop_still_feeds_numerics(self):
        proc = _processor()
        result = NodeOCRResult(node_id="n1")
        result.duration_sub_crop_regions = [
            _region("6.00", 0.96),
        ]
        proc._extract_numeric_candidates(result)
        assert result.numeric_candidates
        assert result.best_numeric[0] == pytest.approx(6.0)


# =============================================================================
# Ghost multi-letter ids
# =============================================================================


class TestActivityIdExtraction:
    def test_single_letter_is_accepted(self):
        assert ReconstructionEngine()._extract_activity_id("A") == "A"

    def test_letter_with_digits_is_accepted(self):
        assert ReconstructionEngine()._extract_activity_id("E1") == "E1"

    def test_short_alphanumeric_stays_accepted(self):
        # Pinned contract: 1-4 alphanumeric characters are still ids.
        assert ReconstructionEngine()._extract_activity_id("AB") == "AB"


# =============================================================================
# Global duplicate uniqueness
# =============================================================================


class TestDuplicateUniqueness:
    def _diagram(self):
        diagram = ReconstructedDiagram(diagram_type="AON")
        diagram.activities = [
            ReconstructedActivity(activity_id="A", position=(10.0, 10.0)),
            ReconstructedActivity(activity_id="A", position=(10.0, 90.0)),
            ReconstructedActivity(activity_id="A_1", position=(200.0, 10.0)),
        ]
        return diagram

    def test_renames_never_collide_with_existing_ids(self):
        diagram = self._diagram()
        ReconstructionEngine()._disambiguate_duplicate_ids(diagram)
        ids = [a.activity_id for a in diagram.activities]
        assert len(ids) == len(set(ids))
        assert "A_1" in ids  # the pre-existing id survives untouched

    def test_duplicate_group_is_surfaced_for_review(self):
        diagram = self._diagram()
        ReconstructionEngine()._disambiguate_duplicate_ids(diagram)
        issues = [
            a for a in diagram.ambiguities
            if a.ambiguity_type == AmbiguityType.DUPLICATE_LABEL
        ]
        assert len(issues) == 1
        assert "A" in issues[0].description
