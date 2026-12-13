"""Seed SQLite database with ~60 realistic road damage records around Hyderabad, India."""

from __future__ import annotations

import argparse
import json
import logging
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from backend.database import BASE_DIR, Detection, SessionLocal, init_db
from backend.detector import draw_detections
from backend.severity import score_detection

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Realistic Hyderabad road corridors and junctions (lat, lng, area_name)
HYDERABAD_LOCATIONS: list[tuple[float, float, str]] = [
    (17.4435, 78.3772, "HITEC City"),
    (17.4401, 78.3489, "Gachibowli"),
    (17.4483, 78.3915, "Madhapur"),
    (17.4319, 78.4074, "Jubilee Hills"),
    (17.4156, 78.4347, "Banjara Hills"),
    (17.4948, 78.3996, "Kukatpally"),
    (17.4399, 78.4983, "Secunderabad"),
    (17.3616, 78.4747, "Charminar"),
    (17.3457, 78.5522, "LB Nagar"),
    (17.4065, 78.5591, "Uppal"),
    (17.4375, 78.4483, "Ameerpet"),
    (17.4447, 78.4664, "Begumpet"),
    (17.4968, 78.3615, "Miyapur"),
    (17.4600, 78.3652, "Kondapur"),
    (17.3850, 78.4867, "Koti"),
    (17.4239, 78.4738, "Khairatabad"),
]

DAMAGE_WEIGHTS = [
    ("pothole", 0.34),
    ("alligator_crack", 0.24),
    ("transverse_crack", 0.22),
    ("longitudinal_crack", 0.20),
]


def _make_synthetic_road_patch(
    damage_type: str,
    bbox: list[float],
    severity_label: str,
    severity_score: float,
    confidence: float,
    raw_path: Path,
    ann_path: Path,
) -> None:
    """Create a synthetic asphalt road thumbnail + annotated copy for rich demo previews."""
    h, w = 360, 480
    rng = np.random.default_rng(abs(hash(raw_path.name)) % (2**32))
    asphalt = rng.integers(58, 86, size=(h, w, 3), dtype=np.uint8)
    # Subtle lane marking
    cv2.line(asphalt, (24, h // 2), (110, h // 2), (210, 210, 200), 4)
    cv2.line(asphalt, (360, h // 2), (456, h // 2), (210, 210, 200), 4)

    x1, y1, x2, y2 = [int(v) for v in bbox]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = max(10, (x2 - x1) // 2), max(10, (y2 - y1) // 2)

    if damage_type == "pothole":
        cv2.ellipse(asphalt, (cx, cy), (rx, ry), 0, 0, 360, (28, 28, 32), -1)
        cv2.ellipse(asphalt, (cx, cy), (rx, ry), 0, 0, 360, (42, 42, 46), 3)
    elif damage_type == "alligator_crack":
        for _ in range(10):
            p1 = (int(rng.integers(x1, max(x1 + 1, x2))), int(rng.integers(y1, max(y1 + 1, y2))))
            p2 = (int(rng.integers(x1, max(x1 + 1, x2))), int(rng.integers(y1, max(y1 + 1, y2))))
            cv2.line(asphalt, p1, p2, (22, 22, 24), 2)
    elif damage_type == "transverse_crack":
        cv2.line(asphalt, (x1 + 4, cy), (x2 - 4, cy + 5), (20, 20, 22), 3)
    else:
        cv2.line(asphalt, (cx, y1 + 4), (cx + 5, y2 - 4), (20, 20, 22), 3)

    cv2.imwrite(str(raw_path), asphalt)
    annotated = draw_detections(
        asphalt,
        [
            {
                "damage_type": damage_type,
                "confidence": confidence,
                "bbox": bbox,
                "severity_label": severity_label,
                "severity_score": severity_score,
            }
        ],
    )
    cv2.imwrite(str(ann_path), annotated)


def seed_database(count: int = 60, reset: bool = False) -> int:
    """Populate the detections table with realistic Hyderabad demo records."""
    init_db()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    try:
        existing = db.query(Detection).count()
        if existing > 0 and not reset:
            logger.info("Database already has %d records. Use --reset to replace.", existing)
            return 0
        if reset and existing > 0:
            db.query(Detection).delete()
            db.commit()
            logger.info("Cleared %d existing records.", existing)

        rng = random.Random(42)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        damage_choices = [d for d, _ in DAMAGE_WEIGHTS]
        damage_probs = [w for _, w in DAMAGE_WEIGHTS]

        # Pre-generate 12 reusable demo thumbnail pairs so seeding is super fast (~0.2s)
        thumb_cache: list[tuple[str, list[float], float, str, float, str, str]] = []
        created = 0

        for idx in range(count):
            damage_type = rng.choices(damage_choices, weights=damage_probs, k=1)[0]
            confidence = round(rng.uniform(0.52, 0.96), 4)

            # Vary box sizes to create natural Low / Medium / High severity spread
            size_tier = rng.choices(["small", "medium", "large"], weights=[0.35, 0.40, 0.25], k=1)[0]
            if size_tier == "small":
                bw, bh = rng.randint(40, 75), rng.randint(35, 65)
            elif size_tier == "medium":
                bw, bh = rng.randint(90, 150), rng.randint(75, 130)
            else:
                bw, bh = rng.randint(170, 260), rng.randint(140, 210)

            if damage_type == "transverse_crack":
                bw, bh = max(bw, 160), min(bh, 55)
            elif damage_type == "longitudinal_crack":
                bw, bh = min(bw, 55), max(bh, 150)

            x1 = rng.randint(25, 480 - bw - 25)
            y1 = rng.randint(25, 360 - bh - 25)
            bbox = [float(x1), float(y1), float(x1 + bw), float(y1 + bh)]

            total_in_frame = rng.choices([1, 2, 3, 6], weights=[0.55, 0.20, 0.15, 0.10], k=1)[0]
            sev = score_detection(
                damage_type=damage_type,
                confidence=confidence,
                bbox=bbox,
                image_shape=(360, 480),
                total_damages_in_frame=total_in_frame,
            )

            base_lat, base_lng, _ = rng.choice(HYDERABAD_LOCATIONS)
            lat = round(base_lat + rng.uniform(-0.012, 0.012), 6)
            lng = round(base_lng + rng.uniform(-0.012, 0.012), 6)

            days_ago = rng.randint(0, 29)
            hours_ago = rng.randint(0, 23)
            ts = now - timedelta(days=days_ago, hours=hours_ago, minutes=rng.randint(0, 59))

            source = rng.choices(["image", "video", "webcam"], weights=[0.6, 0.3, 0.1], k=1)[0]
            status = rng.choices(["Pending", "In Progress", "Repaired"], weights=[0.58, 0.24, 0.18], k=1)[0]

            raw_rel = f"uploads/demo_{idx + 1:02d}.jpg"
            ann_rel = f"outputs/demo_{idx + 1:02d}_annotated.jpg"
            if idx < 16:
                _make_synthetic_road_patch(
                    damage_type=damage_type,
                    bbox=bbox,
                    severity_label=sev.severity_label,
                    severity_score=sev.severity_score,
                    confidence=confidence,
                    raw_path=BASE_DIR / raw_rel,
                    ann_path=BASE_DIR / ann_rel,
                )
                thumb_cache.append(
                    (damage_type, bbox, confidence, sev.severity_label, sev.severity_score, raw_rel, ann_rel)
                )
            else:
                # Reuse one of the generated thumbnails matching damage_type if possible
                matching = [t for t in thumb_cache if t[0] == damage_type]
                chosen = rng.choice(matching or thumb_cache)
                raw_rel, ann_rel = chosen[5], chosen[6]

            record = Detection(
                timestamp=ts,
                damage_type=damage_type,
                confidence=confidence,
                severity_label=sev.severity_label,
                severity_score=sev.severity_score,
                bbox=json.dumps(bbox),
                area_ratio=sev.area_ratio,
                est_cost=sev.est_cost,
                latitude=lat,
                longitude=lng,
                image_path=raw_rel,
                annotated_path=ann_rel,
                source=source,
                status=status,
                reason=sev.reason,
            )
            db.add(record)
            created += 1

        db.commit()
        logger.info("Seeded %d realistic Hyderabad road damage records.", created)
        return created
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed demo road damage data around Hyderabad")
    parser.add_argument("--count", type=int, default=60, help="Number of demo records to generate")
    parser.add_argument("--reset", action="store_true", help="Clear existing records before seeding")
    args = parser.parse_args()
    seed_database(count=args.count, reset=args.reset)
