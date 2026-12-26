"""Versioned intensity-window metadata shared by dataset builders and loaders."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


FIXED_SOURCE_WINDOW_VERSION = "cckagnn-source-volume-window-v1"
FIXED_SOURCE_WINDOW_KEY = "preprocess_intensity_window"


def medical_annotation_path(image_path: str | Path) -> Path:
    """Return the conventional ``images/annots/<medical-stem>.json`` path."""
    path = Path(image_path)
    name = path.name
    stem = name[:-7] if name.lower().endswith(".nii.gz") else path.stem
    return path.parent / "annots" / f"{stem}.json"


def make_fixed_source_window(minimum: float, maximum: float) -> dict[str, Any]:
    """Create validated metadata for fixed full-source-volume normalization."""
    minimum = float(minimum)
    maximum = float(maximum)
    if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum <= minimum:
        raise ValueError(f"invalid intensity window [{minimum}, {maximum}]")
    return {
        "version": FIXED_SOURCE_WINDOW_VERSION,
        "minimum": minimum,
        "maximum": maximum,
        "output_minimum": 0.0,
        "output_maximum": 255.0,
        "source": "full-pir-volume-after-loader-xy-resampling",
    }


def validate_fixed_source_window(value: Any) -> dict[str, Any] | None:
    """Return normalized opt-in metadata, or ``None`` for legacy annotations."""
    if not isinstance(value, Mapping) or value.get("version") != FIXED_SOURCE_WINDOW_VERSION:
        return None
    output = make_fixed_source_window(value.get("minimum"), value.get("maximum"))
    if float(value.get("output_minimum", 0.0)) != 0.0 or float(value.get("output_maximum", 255.0)) != 255.0:
        raise ValueError("fixed source window must map directly to [0, 255]")
    return output


def load_fixed_source_window(image_path: str | Path) -> dict[str, Any] | None:
    """Load opt-in window metadata next to a medical image.

    Missing annotations and annotations without the exact version marker retain
    the historical per-volume normalization behavior.
    """
    annotation_path = medical_annotation_path(image_path)
    if not annotation_path.is_file():
        return None
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    return validate_fixed_source_window(annotation.get(FIXED_SOURCE_WINDOW_KEY))


def yolo_legacy_window_bounds(minimum: float, maximum: float) -> tuple[float, float]:
    """Match the historical YOLO medical loader's CT window calculation."""
    minimum = max(-1000.0, float(minimum))
    maximum = min(float(maximum), minimum + 8000.0)
    if maximum <= minimum:
        raise ValueError(f"degenerate YOLO intensity window [{minimum}, {maximum}]")
    return minimum, maximum
