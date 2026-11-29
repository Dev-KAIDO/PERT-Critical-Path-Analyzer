"""Resolution-independent threshold scaling for CV detection (Batch D).

Absolute pixel thresholds silently change meaning with image resolution: a
15 px minimum side is a big node on a 540 px scan and a speck on a 2000 px
one.  This module rescales a detection config to the image being processed,
relative to a reference minimum dimension, so the same physical structure is
accepted across resolutions.

Scaling is opt-in (``relative_thresholds`` on the config) and, when on,
only ever shrinks thresholds for images below the reference: measured
runs showed that enlarging tolerances on large images snapped arrows to
neighbouring nodes (11.jpeg dependency precision 0.60 -> 0.20).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Tuple

#: Minimum image dimension at which thresholds keep their nominal value.
#: Matches the smallest benchmark image, so the calibration was measured
#: there.
REFERENCE_MIN_DIMENSION = 752

#: Clamp the factor so extreme inputs cannot collapse or explode thresholds.
MIN_SCALE = 0.5
MAX_SCALE = 2.0


def image_scale(
    width: int,
    height: int,
    reference: int = REFERENCE_MIN_DIMENSION,
    allow_upscale: bool = False,
) -> float:
    """Return the resolution factor for an image.

    Small images get proportionally smaller thresholds.  Upscaling is
    opt-in: raising tolerances on large images made arrows snap to the
    wrong nodes in measurement (11.jpeg dependency precision 0.60 -> 0.20).
    """
    if width <= 0 or height <= 0 or reference <= 0:
        return 1.0
    raw = min(width, height) / float(reference)
    upper = MAX_SCALE if allow_upscale else 1.0
    return max(MIN_SCALE, min(upper, raw))


def scaled_length(value: float, scale: float) -> int:
    """Scale a pixel length, never below one pixel."""
    return max(1, int(round(value * scale)))


def scaled_area(value: float, scale: float) -> int:
    """Scale a pixel area, never below one pixel."""
    return max(1, int(round(value * scale * scale)))


def _scaled_fields(
    config: Any,
    scale: float,
    length_fields: Tuple[str, ...],
    area_fields: Tuple[str, ...],
) -> Any:
    changes = {}
    for name in length_fields:
        if hasattr(config, name):
            changes[name] = scaled_length(getattr(config, name), scale)
    for name in area_fields:
        if hasattr(config, name):
            changes[name] = scaled_area(getattr(config, name), scale)
    if not changes:
        return config
    return replace(config, **changes)


SHAPE_LENGTH_FIELDS = (
    "min_rect_side",
    "hough_min_dist",
    "hough_min_radius",
    "hough_max_radius",
    "min_width",
    "min_height",
    "border_margin",
    "duplicate_distance_threshold",
)

SHAPE_AREA_FIELDS = (
    "min_rect_area",
    "max_rect_area",
    "min_circle_area",
    "max_circle_area",
    "min_polygon_area",
    "min_shape_area",
    "max_shape_area",
)

ARROW_LENGTH_FIELDS = (
    "hough_min_line_length",
    "hough_max_line_gap",
    "min_line_length",
    "max_line_length",
    "rectangle_border_tolerance",
    "arrowhead_detection_radius",
    "merge_distance_tolerance",
    "dedup_lateral_tolerance",
    "event_boundary_tolerance",
    "node_connection_tolerance",
    "source_endpoint_tolerance",
    "target_endpoint_tolerance",
)

ARROW_AREA_FIELDS = (
    "arrowhead_min_area",
    "arrowhead_max_area",
)


def scale_shape_config(config: Any, scale: float) -> Any:
    """Return a copy of a shape-detection config scaled for ``scale``."""
    return _scaled_fields(
        config, scale, SHAPE_LENGTH_FIELDS, SHAPE_AREA_FIELDS
    )


def scale_arrow_config(config: Any, scale: float) -> Any:
    """Return a copy of an arrow-detection config scaled for ``scale``."""
    return _scaled_fields(
        config, scale, ARROW_LENGTH_FIELDS, ARROW_AREA_FIELDS
    )
