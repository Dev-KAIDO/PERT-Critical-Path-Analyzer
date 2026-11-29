"""Batch D: resolution-independent thresholds and honest skew reporting."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pert_analyzer.cv.models import (
    ArrowDetectionConfig,
    PreprocessingConfig,
    ShapeDetectionConfig,
)
from pert_analyzer.cv.preprocessing import ImagePreprocessor
from pert_analyzer.cv.relative_thresholds import (
    MAX_SCALE,
    MIN_SCALE,
    REFERENCE_MIN_DIMENSION,
    image_scale,
    scale_arrow_config,
    scale_shape_config,
    scaled_area,
    scaled_length,
)
from pert_analyzer.cv.shape_detection import ShapeDetector


# =============================================================================
# Scale helpers
# =============================================================================


class TestImageScale:
    def test_reference_dimension_is_neutral(self):
        assert image_scale(REFERENCE_MIN_DIMENSION, 2000) == pytest.approx(1.0)
        assert image_scale(2000, REFERENCE_MIN_DIMENSION) == pytest.approx(1.0)

    def test_large_images_keep_nominal_thresholds_by_default(self):
        # Upscaling tolerances was measured to snap arrows to wrong nodes.
        assert image_scale(2000, 1504) == pytest.approx(1.0)

    def test_large_images_scale_up_when_explicitly_allowed(self):
        assert image_scale(2000, 1504, allow_upscale=True) == pytest.approx(2.0)

    def test_small_images_scale_down(self):
        assert image_scale(300, 376) == pytest.approx(0.5)

    def test_clamped(self):
        assert image_scale(10, 10) == pytest.approx(MIN_SCALE)
        assert image_scale(10000, 10000) == pytest.approx(1.0)
        assert image_scale(10000, 10000, allow_upscale=True) == pytest.approx(MAX_SCALE)

    def test_invalid_dimensions_are_neutral(self):
        assert image_scale(0, 100) == pytest.approx(1.0)
        assert image_scale(100, -5) == pytest.approx(1.0)


class TestScaledPrimitives:
    def test_length_never_below_one(self):
        assert scaled_length(15, 0.5) == 8
        assert scaled_length(0.1, 0.5) == 1

    def test_area_uses_squared_scale(self):
        assert scaled_area(200, 2.0) == 800
        assert scaled_area(200, 0.5) == 50


class TestConfigScaling:
    def test_shape_config_scales_lengths_and_areas(self):
        cfg = ShapeDetectionConfig()
        scaled = scale_shape_config(cfg, 2.0)
        assert scaled.min_width == cfg.min_width * 2
        assert scaled.min_height == cfg.min_height * 2
        assert scaled.min_shape_area == cfg.min_shape_area * 4
        assert scaled.max_shape_area == cfg.max_shape_area * 4

    def test_shape_config_is_not_mutated(self):
        cfg = ShapeDetectionConfig()
        before = cfg.min_width
        scale_shape_config(cfg, 2.0)
        assert cfg.min_width == before

    def test_arrow_config_scales_tolerances_and_areas(self):
        cfg = ArrowDetectionConfig()
        scaled = scale_arrow_config(cfg, 2.0)
        assert scaled.source_endpoint_tolerance == cfg.source_endpoint_tolerance * 2
        assert scaled.node_connection_tolerance == cfg.node_connection_tolerance * 2
        assert scaled.arrowhead_min_area == cfg.arrowhead_min_area * 4


# =============================================================================
# Detectors honour the flag
# =============================================================================


def _rect_image(width: int, height: int) -> np.ndarray:
    image = np.full((height, width), 255, dtype=np.uint8)
    cv2.rectangle(
        image,
        (width // 4, height // 4),
        (width // 2, height // 2),
        0,
        3,
    )
    return image


class TestShapeDetectorRelativeThresholds:
    def _spy(self, monkeypatch, engine, seen):
        def spy(contour, hierarchy, index, image_dims):
            seen["min_width"] = engine._config.min_width
            seen["min_shape_area"] = engine._config.min_shape_area
            return None

        monkeypatch.setattr(engine, "_classify_contour", spy)

    def test_scales_down_for_a_small_image(self, monkeypatch):
        engine = ShapeDetector(
            ShapeDetectionConfig(
                relative_thresholds=True, threshold_reference_dim=400
            )
        )
        seen = {}
        self._spy(monkeypatch, engine, seen)
        engine._detect_shapes(_rect_image(200, 200))
        assert seen["min_width"] == 8  # 15 * 0.5
        assert seen["min_shape_area"] == 50  # 200 * 0.5^2

    def test_large_image_keeps_nominal_values(self, monkeypatch):
        engine = ShapeDetector(
            ShapeDetectionConfig(
                relative_thresholds=True, threshold_reference_dim=100
            )
        )
        seen = {}
        self._spy(monkeypatch, engine, seen)
        engine._detect_shapes(_rect_image(200, 200))
        assert seen["min_width"] == 15
        assert seen["min_shape_area"] == 200

    def test_config_is_restored_after_detection(self, monkeypatch):
        engine = ShapeDetector(
            ShapeDetectionConfig(
                relative_thresholds=True, threshold_reference_dim=400
            )
        )
        self._spy(monkeypatch, engine, {})
        engine._detect_shapes(_rect_image(200, 200))
        assert engine._config.min_width == 15
        assert engine._config.min_shape_area == 200

    def test_absolute_mode_is_unchanged(self, monkeypatch):
        engine = ShapeDetector(ShapeDetectionConfig(relative_thresholds=False))
        seen = {}
        self._spy(monkeypatch, engine, seen)
        engine._detect_shapes(_rect_image(400, 400))
        assert seen["min_width"] == 15
        assert seen["min_shape_area"] == 200


# =============================================================================
# Skew estimation
# =============================================================================


def _grid_image(width: int = 600, height: int = 400) -> np.ndarray:
    image = np.full((height, width), 255, dtype=np.uint8)
    for y in range(40, height, 80):
        cv2.line(image, (20, y), (width - 20, y), 0, 2)
    for x in range(40, width, 80):
        cv2.line(image, (x, 20), (x, height - 20), 0, 2)
    return image


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=255
    )


class TestSkewEstimation:
    def test_straight_grid_has_no_skew(self):
        result = ImagePreprocessor(PreprocessingConfig()).process_image(
            _grid_image()
        )
        assert result.rotation_angle == pytest.approx(0.0, abs=0.5)
        assert result.skew_detected is False
        assert result.was_deskewed is False

    def test_rotated_grid_reports_skew_without_claiming_deskew(self):
        result = ImagePreprocessor(PreprocessingConfig()).process_image(
            _rotate(_grid_image(), 3.0)
        )
        assert abs(result.rotation_angle) == pytest.approx(3.0, abs=1.0)
        assert result.skew_detected is True
        # Nothing was rotated, so the flag must stay honest.
        assert result.was_deskewed is False
        assert any("not applied" in w for w in result.warnings)

    def test_diagonal_only_image_reports_no_skew(self):
        image = np.full((400, 400), 255, dtype=np.uint8)
        for offset in range(-200, 200, 40):
            cv2.line(
                image,
                (0, 200 + offset),
                (400, 400 + offset),
                0,
                2,
            )
        result = ImagePreprocessor(PreprocessingConfig()).process_image(image)
        assert result.rotation_angle == pytest.approx(0.0, abs=0.5)
        assert result.skew_detected is False

    def test_deskew_disabled_keeps_zero(self):
        result = ImagePreprocessor(
            PreprocessingConfig(enable_deskew=False)
        ).process_image(_rotate(_grid_image(), 3.0))
        assert result.rotation_angle == 0.0
        assert result.skew_detected is False
