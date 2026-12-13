"""Video processing with Ultralytics ByteTrack deduplication."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.detector import (
    BASE_DIR,
    RoadDamageDetector,
    _detect_demo_road_anomalies,
    draw_detections,
    normalize_damage_class,
)
from backend.severity import score_frame_detections

logger = logging.getLogger(__name__)


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class _FallbackIoUTracker:
    """Simple IoU-based track-ID assigner used only when ByteTrack fails or in heuristic demo fallback."""

    def __init__(self, iou_threshold: float = 0.35, max_age: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}

    def update(self, detections: list[dict[str, Any]], frame_idx: int) -> list[dict[str, Any]]:
        # Expire stale tracks
        stale = [
            tid for tid, info in self.tracks.items() if frame_idx - info["last_seen"] > self.max_age
        ]
        for tid in stale:
            del self.tracks[tid]

        assigned: list[dict[str, Any]] = []
        used_ids: set[int] = set()
        for det in detections:
            best_tid = None
            best_iou = self.iou_threshold
            for tid, info in self.tracks.items():
                if tid in used_ids or info["damage_type"] != det["damage_type"]:
                    continue
                iou = _compute_iou(det["bbox"], info["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self.next_id
                self.next_id += 1

            used_ids.add(best_tid)
            self.tracks[best_tid] = {
                "bbox": det["bbox"],
                "damage_type": det["damage_type"],
                "last_seen": frame_idx,
            }
            det_copy = dict(det)
            det_copy["track_id"] = best_tid
            assigned.append(det_copy)
        return assigned


def _create_video_writer(output_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create a VideoWriter using mp4v (with MJPG/XVID fallback if needed)."""
    for fourcc_code in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {output_path}")


def process_video(
    video_path: Path,
    detector: RoadDamageDetector,
    uploads_dir: Path,
    outputs_dir: Path,
    conf_threshold: float = 0.25,
    frame_skip: int = 1,
) -> dict[str, Any]:
    """Process a road video with ByteTrack deduplication and write an annotated MP4.

    Each unique tracked damage is kept once (selecting its highest-confidence frame)
    and saved as a thumbnail pair in uploads/ and outputs/ for database logging.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video has invalid dimensions.")

    run_id = uuid.uuid4().hex[:10]
    annotated_video_name = f"video_{run_id}_annotated.mp4"
    annotated_video_path = outputs_dir / annotated_video_name
    writer = _create_video_writer(annotated_video_path, fps, width, height)

    tracked_best: dict[int, dict[str, Any]] = {}
    fallback_tracker = _FallbackIoUTracker()
    bytetrack_enabled = detector.model is not None

    frame_idx = 0
    processed_frames = 0
    last_scored: list[dict[str, Any]] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_skip > 1 and (frame_idx % frame_skip != 0):
                annotated_frame = draw_detections(frame, last_scored)
                writer.write(annotated_frame)
                frame_idx += 1
                continue

            processed_frames += 1
            raw_frame_dets: list[dict[str, Any]] = []

            if bytetrack_enabled and detector.model is not None:
                try:
                    results = detector.model.track(
                        source=frame,
                        persist=True,
                        conf=conf_threshold,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )
                    if results:
                        res = results[0]
                        names = getattr(res, "names", {}) or getattr(detector.model, "names", {})
                        boxes = res.boxes
                        if boxes is not None and len(boxes) > 0:
                            xyxy_list = boxes.xyxy.cpu().tolist()
                            conf_list = boxes.conf.cpu().tolist()
                            cls_list = boxes.cls.cpu().tolist()
                            id_list = (
                                boxes.id.int().cpu().tolist()
                                if boxes.id is not None
                                else [None] * len(xyxy_list)
                            )
                            for xyxy, conf, cls_idx, tid in zip(
                                xyxy_list, conf_list, cls_list, id_list
                            ):
                                cls_id = int(cls_idx)
                                raw_name = (
                                    names.get(cls_id, str(cls_id))
                                    if isinstance(names, dict)
                                    else str(cls_id)
                                )
                                raw_frame_dets.append(
                                    {
                                        "damage_type": normalize_damage_class(raw_name, cls_id),
                                        "confidence": round(float(conf), 4),
                                        "bbox": [round(float(v), 2) for v in xyxy],
                                        "track_id": int(tid) if tid is not None else None,
                                    }
                                )
                except Exception as exc:
                    logger.warning(
                        "ByteTrack invocation failed (%s); switching to IoU fallback tracker.", exc
                    )
                    bytetrack_enabled = False

            # Demo-mode fallback if generic COCO model produced no detections on this frame
            used_demo_heuristic = False
            if detector.demo_mode and not raw_frame_dets:
                heuristic_dets = _detect_demo_road_anomalies(frame, conf_threshold)
                if heuristic_dets:
                    raw_frame_dets = fallback_tracker.update(heuristic_dets, frame_idx)
                    used_demo_heuristic = True

            # Ensure every detection has a track_id for deduplication
            if any(d.get("track_id") is None for d in raw_frame_dets):
                raw_frame_dets = fallback_tracker.update(raw_frame_dets, frame_idx)

            scored_dets = score_frame_detections(
                raw_frame_dets,
                image_shape=(height, width),
                demo_note=detector.demo_mode and (used_demo_heuristic or bool(raw_frame_dets)),
            )
            last_scored = scored_dets
            annotated_frame = draw_detections(frame, scored_dets)
            writer.write(annotated_frame)

            # Deduplicate by track_id: keep highest-confidence snapshot per unique track
            for det in scored_dets:
                tid = int(det["track_id"])
                existing = tracked_best.get(tid)
                if existing is None or det["confidence"] > existing["detection"]["confidence"]:
                    tracked_best[tid] = {
                        "detection": det,
                        "raw_frame": frame.copy(),
                        "annotated_frame": annotated_frame.copy(),
                        "frame_idx": frame_idx,
                    }

            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    # Save thumbnail snapshots for each unique tracked damage
    unique_detections: list[dict[str, Any]] = []
    for tid, payload in sorted(tracked_best.items(), key=lambda kv: kv[0]):
        det = dict(payload["detection"])
        raw_thumb_name = f"video_{run_id}_track_{tid}_raw.jpg"
        ann_thumb_name = f"video_{run_id}_track_{tid}_ann.jpg"
        raw_thumb_path = uploads_dir / raw_thumb_name
        ann_thumb_path = outputs_dir / ann_thumb_name

        cv2.imwrite(str(raw_thumb_path), payload["raw_frame"])
        cv2.imwrite(str(ann_thumb_path), payload["annotated_frame"])

        det["image_path"] = raw_thumb_path.relative_to(BASE_DIR).as_posix()
        det["annotated_path"] = ann_thumb_path.relative_to(BASE_DIR).as_posix()
        det["frame_idx"] = payload["frame_idx"]
        unique_detections.append(det)

    return {
        "detections": unique_detections,
        "total_frames": total_frames or frame_idx,
        "processed_frames": processed_frames,
        "fps": round(float(fps), 2),
        "annotated_video_path": annotated_video_path.relative_to(BASE_DIR).as_posix(),
    }
