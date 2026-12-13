"""YOLOv8 road damage detector with graceful demo-mode fallback."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv

from backend.severity import score_frame_detections

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DAMAGE_CLASSES: list[str] = [
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole",
]

RDD_ALIAS_MAP: dict[str, str] = {
    "d00": "longitudinal_crack",
    "d10": "transverse_crack",
    "d20": "alligator_crack",
    "d40": "pothole",
    "longitudinal_crack": "longitudinal_crack",
    "transverse_crack": "transverse_crack",
    "alligator_crack": "alligator_crack",
    "pothole": "pothole",
    "longitudinal crack": "longitudinal_crack",
    "transverse crack": "transverse_crack",
    "alligator crack": "alligator_crack",
}

# BGR colors for OpenCV annotations matching severity levels
SEVERITY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Low": (80, 200, 80),      # Green
    "Medium": (0, 195, 255),   # Amber/Yellow
    "High": (60, 60, 235),     # Red
}


def normalize_damage_class(raw_name: str, class_id: int = 0) -> str:
    """Normalize a model class name (including RDD2022 codes) into a canonical class."""
    key = str(raw_name).strip().lower()
    if key in RDD_ALIAS_MAP:
        return RDD_ALIAS_MAP[key]
    return DAMAGE_CLASSES[int(class_id) % len(DAMAGE_CLASSES)]


def draw_detections(image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw color-coded bounding boxes and severity labels on a copy of the image."""
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.48, min(0.85, min(h, w) / 900.0))

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        sev_label = det.get("severity_label", "Low")
        color = SEVERITY_COLORS_BGR.get(sev_label, (80, 200, 80))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        cls_text = det["damage_type"].replace("_", " ")
        conf = float(det.get("confidence", 0.0))
        score = float(det.get("severity_score", 0.0))
        track_part = f" #{det['track_id']}" if det.get("track_id") is not None else ""
        label_text = f"{cls_text}{track_part} ({conf:.2f}) | {sev_label} {score:.1f}"

        (tw, th), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        text_y = y1 - 8 if y1 - th - 10 >= 0 else min(h - 4, y1 + th + 10)
        bg_y1 = max(0, text_y - th - 4)
        bg_y2 = min(h, text_y + baseline + 2)
        bg_x2 = min(w, x1 + tw + 8)

        cv2.rectangle(annotated, (x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            annotated,
            label_text,
            (x1 + 4, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return annotated


def _detect_demo_road_anomalies(
    image_bgr: np.ndarray, conf_threshold: float
) -> list[dict[str, Any]]:
    """Lightweight OpenCV road-anomaly heuristic used ONLY in demo mode when COCO YOLO finds 0 objects.

    Allows uploading road photos or sample pothole/crack images during a demo without a trained best.pt
    and still receiving realistic bounding boxes rather than an empty result. Blank/uniform images
    return 0 detections.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Ignore nearly uniform images
    if float(np.std(gray)) < 12.0:
        return []

    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    mean_val = float(np.mean(blurred))
    dark_thresh = max(25, int(mean_val * 0.62))
    _, dark_mask = cv2.threshold(blurred, dark_thresh, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(300.0, (h * w) * 0.002)
    max_area = (h * w) * 0.45

    candidates: list[dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1.0, float(bh))
        solidity = area / max(1.0, float(bw * bh))

        if aspect > 2.8:
            damage_type = "transverse_crack"
        elif aspect < 0.42:
            damage_type = "longitudinal_crack"
        elif solidity < 0.48:
            damage_type = "alligator_crack"
        else:
            damage_type = "pothole"

        # Derive pseudo-confidence from contrast against surroundings
        roi = gray[y : y + bh, x : x + bw]
        contrast = max(0.0, (mean_val - float(np.mean(roi))) / max(1.0, mean_val))
        conf = round(min(0.92, max(0.38, 0.45 + contrast * 0.65)), 4)
        if conf < conf_threshold:
            continue

        candidates.append(
            {
                "damage_type": damage_type,
                "confidence": conf,
                "bbox": [float(x), float(y), float(x + bw), float(y + bh)],
            }
        )

    candidates.sort(key=lambda d: d["confidence"], reverse=True)
    return candidates[:8]


class RoadDamageDetector:
    """Manages YOLOv8 model loading, inference, and demo-mode fallback."""

    def __init__(self, model_path: str | None = None) -> None:
        env_path = model_path or os.getenv("MODEL_PATH", "models/best.pt")
        self.configured_model_path = env_path
        resolved = Path(env_path)
        if not resolved.is_absolute():
            resolved = BASE_DIR / resolved
        self.model_path = resolved

        self.model: Any = None
        self.demo_mode: bool = False
        self.model_loaded: bool = False
        self.load_error: str | None = None

        self._load_model()

    def _load_model(self) -> None:
        """Load custom best.pt if present; otherwise safely fall back to yolov8n.pt."""
        yolo_cfg_dir = BASE_DIR / ".ultralytics"
        yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg_dir))
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover
            self.demo_mode = True
            self.model_loaded = False
            self.load_error = f"Ultralytics import failed: {exc}"
            logger.error(self.load_error)
            return

        if self.model_path.exists() and self.model_path.is_file():
            try:
                self.model = YOLO(str(self.model_path))
                self.demo_mode = False
                self.model_loaded = True
                logger.info("Loaded custom road damage model from %s", self.model_path)
                return
            except Exception as exc:
                logger.warning(
                    "Failed to load custom model at %s (%s). Falling back to yolov8n.pt.",
                    self.model_path,
                    exc,
                )

        # Fallback to generic yolov8n.pt
        self.demo_mode = True
        fallback_local = BASE_DIR / "yolov8n.pt"
        fallback_target = str(fallback_local) if fallback_local.exists() else "yolov8n.pt"
        try:
            self.model = YOLO(fallback_target)
            self.model_loaded = True
            logger.warning(
                "Demo mode active: custom model not found at %s. Loaded generic %s.",
                self.model_path,
                fallback_target,
            )
        except Exception as exc:
            self.model = None
            self.model_loaded = False
            self.load_error = f"Fallback yolov8n.pt unavailable: {exc}"
            logger.warning(
                "Demo mode active without YOLO weights (%s). Heuristic fallback only.",
                exc,
            )

    def get_status(self) -> dict[str, Any]:
        """Return detector health metadata for the /health endpoint and dashboard."""
        return {
            "model_path": str(self.configured_model_path),
            "custom_model_exists": self.model_path.exists(),
            "model_loaded": self.model_loaded,
            "demo_mode": self.demo_mode,
            "classes": DAMAGE_CLASSES,
            "load_error": self.load_error,
        }

    def detect_image(
        self, image_bgr: np.ndarray, conf_threshold: float = 0.25
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Run detection and severity scoring on a single BGR image.

        Returns:
            (scored_detections, annotated_image_bgr)
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty or invalid image provided for detection.")

        h, w = image_bgr.shape[:2]
        raw_detections: list[dict[str, Any]] = []

        if self.model is not None:
            results = self.model.predict(
                source=image_bgr, conf=conf_threshold, verbose=False
            )
            if results:
                res = results[0]
                names = getattr(res, "names", {}) or getattr(self.model, "names", {})
                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_list = boxes.xyxy.cpu().tolist()
                    conf_list = boxes.conf.cpu().tolist()
                    cls_list = boxes.cls.cpu().tolist()
                    for xyxy, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
                        cls_id = int(cls_idx)
                        raw_name = (
                            names.get(cls_id, str(cls_id))
                            if isinstance(names, dict)
                            else str(cls_id)
                        )
                        damage_type = normalize_damage_class(raw_name, cls_id)
                        raw_detections.append(
                            {
                                "damage_type": damage_type,
                                "confidence": round(float(conf), 4),
                                "bbox": [round(float(v), 2) for v in xyxy],
                            }
                        )

        # In demo mode, if generic COCO yolov8n.pt yields nothing on a road surface photo,
        # use the OpenCV road anomaly heuristic so demo workflows still show boxes & scores.
        used_fallback_heuristic = False
        if self.demo_mode and not raw_detections:
            raw_detections = _detect_demo_road_anomalies(image_bgr, conf_threshold)
            used_fallback_heuristic = len(raw_detections) > 0

        scored = score_frame_detections(
            raw_detections,
            image_shape=(h, w),
            demo_note=self.demo_mode and (used_fallback_heuristic or bool(raw_detections)),
        )
        annotated = draw_detections(image_bgr, scored)
        return scored, annotated


_detector_instance: RoadDamageDetector | None = None


def get_detector() -> RoadDamageDetector:
    """Singleton accessor for the RoadDamageDetector."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = RoadDamageDetector()
    return _detector_instance
