"""Explainable severity scoring and repair cost estimation for road damages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

# ==============================================================================
# Configurable Severity & Repair Cost Parameters
# ==============================================================================

SEVERITY_THRESHOLDS: dict[str, float] = {
    "low_max": 5.0,     # score < 5.0 -> Low
    "medium_max": 12.0, # 5.0 <= score <= 12.0 -> Medium; > 12.0 -> High
}

CLASS_WEIGHTS: dict[str, float] = {
    "pothole": 3.0,
    "alligator_crack": 2.5,
    "transverse_crack": 1.5,
    "longitudinal_crack": 1.0,
}

# Threshold pairs (min_count, bonus_points) evaluated from highest to lowest.
COUNT_BONUSES: list[tuple[int, float]] = [
    (6, 5.0),
    (3, 2.0),
]

REPAIR_COST_CONFIG: dict[str, Any] = {
    "pixels_per_meter": 100.0,  # Assumed scale: 100 px = 1 meter (10,000 px^2 = 1 m^2)
    "currency": "INR",
    "currency_symbol": "₹",
    "min_cost": 250.0,
    "rate_per_sqm": {
        "pothole": 1800.0,
        "alligator_crack": 1500.0,
        "transverse_crack": 950.0,
        "longitudinal_crack": 850.0,
    },
}

DAMAGE_DISPLAY_NAMES: dict[str, str] = {
    "pothole": "Pothole",
    "alligator_crack": "Alligator crack",
    "transverse_crack": "Transverse crack",
    "longitudinal_crack": "Longitudinal crack",
}


@dataclass
class SeverityResult:
    """Structured severity score, classification, cost estimate, and explanation."""

    severity_score: float
    severity_label: str
    area_ratio: float
    est_cost: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _confidence_phrase(confidence: float) -> str:
    if confidence >= 0.75:
        return "high confidence"
    if confidence >= 0.45:
        return "moderate confidence"
    return "low confidence"


def _compute_count_bonus(total_damages_in_frame: int) -> float:
    for min_count, bonus in COUNT_BONUSES:
        if total_damages_in_frame >= min_count:
            return bonus
    return 0.0


def map_score_to_label(score: float) -> str:
    """Map numerical severity score to Low, Medium, or High."""
    if score < SEVERITY_THRESHOLDS["low_max"]:
        return "Low"
    if score <= SEVERITY_THRESHOLDS["medium_max"]:
        return "Medium"
    return "High"


def estimate_repair_cost(damage_type: str, bbox_area_px: float) -> float:
    """Estimate repair cost from bounding-box area using configured pixel-to-meter scale."""
    px_per_m = float(REPAIR_COST_CONFIG["pixels_per_meter"])
    area_sqm = max(0.0, bbox_area_px) / (px_per_m ** 2)
    rates: dict[str, float] = REPAIR_COST_CONFIG["rate_per_sqm"]
    rate = float(rates.get(damage_type, 1000.0))
    raw_cost = area_sqm * rate
    return round(max(float(REPAIR_COST_CONFIG["min_cost"]), raw_cost), 2)


def score_detection(
    damage_type: str,
    confidence: float,
    bbox: Iterable[float],
    image_shape: tuple[int, int],
    total_damages_in_frame: int = 1,
    demo_note: bool = False,
) -> SeverityResult:
    """Compute explainable severity score, label, repair cost, and human-readable reason.

    Args:
        damage_type: Canonical road damage class name.
        confidence: Detection confidence in [0, 1].
        bbox: Bounding box [x1, y1, x2, y2] in pixel coordinates.
        image_shape: (height, width) of the frame in pixels.
        total_damages_in_frame: Total number of detections in the same frame/image.
        demo_note: Whether to append a demo-mode indicator to the reason string.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    img_h, img_w = int(image_shape[0]), int(image_shape[1])

    bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    image_area = max(1.0, float(img_h * img_w))
    area_ratio = bbox_area / image_area

    class_weight = float(CLASS_WEIGHTS.get(damage_type, 1.0))
    base_score = (class_weight * area_ratio * 100.0) + (float(confidence) * 5.0)
    count_bonus = _compute_count_bonus(total_damages_in_frame)

    score = round(base_score + count_bonus, 2)
    label = map_score_to_label(score)
    est_cost = estimate_repair_cost(damage_type, bbox_area)

    display_name = DAMAGE_DISPLAY_NAMES.get(
        damage_type, damage_type.replace("_", " ").capitalize()
    )
    pct = area_ratio * 100.0
    reason = f"{display_name} covering {pct:.1f}% of frame, {_confidence_phrase(confidence)}"
    if count_bonus > 0:
        reason += f" (+{int(count_bonus)} cluster bonus for {total_damages_in_frame} damages)"
    if demo_note:
        reason += " [demo fallback]"

    return SeverityResult(
        severity_score=score,
        severity_label=label,
        area_ratio=round(area_ratio, 6),
        est_cost=est_cost,
        reason=reason,
    )


def score_frame_detections(
    raw_detections: list[dict[str, Any]],
    image_shape: tuple[int, int],
    demo_note: bool = False,
) -> list[dict[str, Any]]:
    """Attach severity scores, labels, costs, and reasons to all detections in a frame."""
    total_count = len(raw_detections)
    enriched: list[dict[str, Any]] = []
    for det in raw_detections:
        sev = score_detection(
            damage_type=det["damage_type"],
            confidence=float(det["confidence"]),
            bbox=det["bbox"],
            image_shape=image_shape,
            total_damages_in_frame=total_count,
            demo_note=demo_note,
        )
        merged = dict(det)
        merged.update(sev.to_dict())
        enriched.append(merged)
    return enriched
