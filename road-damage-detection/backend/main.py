"""FastAPI application for the AI-Based Road Damage Detection System."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import ExifTags, Image
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import (
    BASE_DIR,
    VALID_SOURCES,
    VALID_STATUSES,
    Detection,
    detection_to_dict,
    get_db,
    init_db,
)
from backend.detector import get_detector
from backend.report import generate_pdf_report
from backend.tracker import process_video

load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

for _folder in (UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_SIZE_MB", "20")) * 1024 * 1024
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_SIZE_MB", "100")) * 1024 * 1024


class StatusUpdatePayload(BaseModel):
    """Request body for updating a detection's repair status."""

    status: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database and warm up the YOLO detector on startup."""
    init_db()
    detector = get_detector()
    logger.info("Detector ready: %s", detector.get_status())
    yield


app = FastAPI(
    title="AI-Based Road Damage Detection API",
    description="YOLOv8 road damage detection, explainable severity scoring, ByteTrack video tracking, and reporting API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    """Convert EXIF GPS DMS tuple into signed decimal degrees."""
    try:
        deg = float(dms[0])
        minutes = float(dms[1])
        seconds = float(dms[2])
        decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
        if str(ref).upper() in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except Exception:
        return None


def extract_exif_gps(image_bytes: bytes) -> tuple[float | None, float | None]:
    """Extract GPS latitude and longitude from image EXIF metadata if available."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        exif = img.getexif()
        if not exif:
            return None, None

        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps_ifd:
            return None, None

        gps_parsed = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat_dms = gps_parsed.get("GPSLatitude")
        lat_ref = gps_parsed.get("GPSLatitudeRef", "N")
        lng_dms = gps_parsed.get("GPSLongitude")
        lng_ref = gps_parsed.get("GPSLongitudeRef", "E")

        if lat_dms and lng_dms:
            return _dms_to_decimal(lat_dms, lat_ref), _dms_to_decimal(lng_dms, lng_ref)
    except Exception as exc:
        logger.debug("EXIF GPS extraction skipped: %s", exc)
    return None, None


def _base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _apply_report_filters(
    query: Any,
    severity: str | None = None,
    damage_type: str | None = None,
    status: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> Any:
    """Apply optional report filters cleanly to a SQLAlchemy Detection query."""
    if severity and severity.lower() != "all":
        query = query.filter(Detection.severity_label == severity)
    if damage_type and damage_type.lower() != "all":
        query = query.filter(Detection.damage_type == damage_type)
    if status and status.lower() != "all":
        query = query.filter(Detection.status == status)
    if start_date:
        try:
            start_dt = datetime.fromisoformat(start_date)
            query = query.filter(Detection.timestamp >= start_dt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid start_date: {start_date}") from exc
    if end_date:
        try:
            end_dt = datetime.fromisoformat(end_date)
            if len(end_date) == 10:  # YYYY-MM-DD -> include entire day
                end_dt = end_dt + timedelta(days=1) - timedelta(seconds=1)
            query = query.filter(Detection.timestamp <= end_dt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid end_date: {end_date}") from exc
    return query


def _compute_stats(db: Session) -> dict[str, Any]:
    """Aggregate summary statistics, counts by type/severity/status, and daily counts."""
    records = db.query(Detection).all()
    total = len(records)

    type_counts = Counter(r.damage_type for r in records)
    severity_counts = Counter(r.severity_label for r in records)
    status_counts = Counter(r.status for r in records)
    total_cost = round(sum(float(r.est_cost or 0.0) for r in records), 2)

    most_common_type = type_counts.most_common(1)[0][0] if type_counts else "N/A"

    daily_counts: dict[str, int] = {}
    for r in records:
        if r.timestamp:
            day_key = r.timestamp.strftime("%Y-%m-%d")
            daily_counts[day_key] = daily_counts.get(day_key, 0) + 1

    detections_per_day = [
        {"date": day, "count": count} for day, count in sorted(daily_counts.items())
    ]

    return {
        "total_detections": total,
        "high_severity_count": severity_counts.get("High", 0),
        "medium_severity_count": severity_counts.get("Medium", 0),
        "low_severity_count": severity_counts.get("Low", 0),
        "most_common_type": most_common_type,
        "total_estimated_cost": total_cost,
        "counts_by_type": dict(type_counts),
        "counts_by_severity": {
            "High": severity_counts.get("High", 0),
            "Medium": severity_counts.get("Medium", 0),
            "Low": severity_counts.get("Low", 0),
        },
        "counts_by_status": {
            "Pending": status_counts.get("Pending", 0),
            "In Progress": status_counts.get("In Progress", 0),
            "Repaired": status_counts.get("Repaired", 0),
        },
        "detections_per_day": detections_per_day,
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return API and model health status."""
    detector = get_detector()
    return {
        "status": "ok",
        **detector.get_status(),
    }


@app.get("/metrics")
def model_metrics() -> dict[str, Any]:
    """Return evaluation metrics from models/metrics.json if available."""
    metrics_file = MODELS_DIR / "metrics.json"
    if not metrics_file.exists():
        return {"available": False, "metrics": None}
    try:
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        return {"available": True, "metrics": data}
    except Exception as exc:
        logger.warning("Failed to read metrics.json: %s", exc)
        return {"available": False, "metrics": None}


@app.post("/detect/image")
async def detect_image_endpoint(
    request: Request,
    file: UploadFile = File(...),
    lat: float | None = Form(default=None),
    lng: float | None = Form(default=None),
    confidence: float = Form(default=0.25),
    source: str = Form(default="image"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Detect road damage in an uploaded image, score severity, and persist results."""
    filename = file.filename or "upload.jpg"
    ext = Path(filename).suffix.lower() or ".jpg"
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}",
        )

    if source not in VALID_SOURCES:
        source = "image"
    confidence = max(0.05, min(0.95, float(confidence)))

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    np_arr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    # Auto-read EXIF GPS if manual coordinates were not provided
    exif_used = False
    if lat is None or lng is None:
        exif_lat, exif_lng = extract_exif_gps(contents)
        if exif_lat is not None and exif_lng is not None:
            lat, lng = exif_lat, exif_lng
            exif_used = True

    uid = uuid.uuid4().hex[:10]
    raw_path = UPLOADS_DIR / f"img_{uid}{ext}"
    ann_path = OUTPUTS_DIR / f"img_{uid}_annotated.jpg"

    raw_path.write_bytes(contents)

    detector = get_detector()
    try:
        detections, annotated_bgr = detector.detect_image(image_bgr, conf_threshold=confidence)
    except Exception as exc:
        logger.exception("Image detection failed")
        raise HTTPException(status_code=500, detail=f"Detection error: {exc}") from exc

    cv2.imwrite(str(ann_path), annotated_bgr)

    raw_rel = raw_path.relative_to(BASE_DIR).as_posix()
    ann_rel = ann_path.relative_to(BASE_DIR).as_posix()
    base = _base_url(request)

    saved_records: list[dict[str, Any]] = []
    for det in detections:
        record = Detection(
            damage_type=det["damage_type"],
            confidence=float(det["confidence"]),
            severity_label=det["severity_label"],
            severity_score=float(det["severity_score"]),
            bbox=json.dumps(det["bbox"]),
            area_ratio=float(det["area_ratio"]),
            est_cost=float(det["est_cost"]),
            latitude=lat,
            longitude=lng,
            image_path=raw_rel,
            annotated_path=ann_rel,
            source=source,
            status="Pending",
            reason=det.get("reason", ""),
        )
        db.add(record)
        db.flush()
        saved_records.append(detection_to_dict(record, base_url=base))

    db.commit()

    return {
        "demo_mode": detector.demo_mode,
        "count": len(saved_records),
        "detections": saved_records,
        "image_path": raw_rel,
        "annotated_path": ann_rel,
        "image_url": f"{base}/{raw_rel}",
        "annotated_image_url": f"{base}/{ann_rel}",
        "gps": {"latitude": lat, "longitude": lng, "exif_extracted": exif_used},
        "total_est_cost": round(sum(d["est_cost"] for d in saved_records), 2),
    }


@app.post("/detect/video")
async def detect_video_endpoint(
    request: Request,
    file: UploadFile = File(...),
    lat: float | None = Form(default=None),
    lng: float | None = Form(default=None),
    confidence: float = Form(default=0.25),
    frame_skip: int = Form(default=1),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Process a road video with ByteTrack deduplication and persist unique detections."""
    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    confidence = max(0.05, min(0.95, float(confidence)))
    frame_skip = max(1, min(10, int(frame_skip)))

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(contents) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Video exceeds maximum allowed size of {MAX_VIDEO_BYTES // (1024 * 1024)} MB.",
        )

    uid = uuid.uuid4().hex[:10]
    raw_video_path = UPLOADS_DIR / f"vid_{uid}{ext}"
    raw_video_path.write_bytes(contents)

    detector = get_detector()
    try:
        result = process_video(
            video_path=raw_video_path,
            detector=detector,
            uploads_dir=UPLOADS_DIR,
            outputs_dir=OUTPUTS_DIR,
            conf_threshold=confidence,
            frame_skip=frame_skip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Video detection failed")
        raise HTTPException(status_code=500, detail=f"Video processing error: {exc}") from exc

    base = _base_url(request)
    saved_records: list[dict[str, Any]] = []
    for det in result["detections"]:
        record = Detection(
            damage_type=det["damage_type"],
            confidence=float(det["confidence"]),
            severity_label=det["severity_label"],
            severity_score=float(det["severity_score"]),
            bbox=json.dumps(det["bbox"]),
            area_ratio=float(det["area_ratio"]),
            est_cost=float(det["est_cost"]),
            latitude=lat,
            longitude=lng,
            image_path=det["image_path"],
            annotated_path=det["annotated_path"],
            source="video",
            status="Pending",
            reason=det.get("reason", ""),
        )
        db.add(record)
        db.flush()
        item = detection_to_dict(record, base_url=base)
        item["track_id"] = det.get("track_id")
        saved_records.append(item)

    db.commit()

    ann_video_rel = result["annotated_video_path"]
    type_summary = dict(Counter(d["damage_type"] for d in saved_records))
    sev_summary = dict(Counter(d["severity_label"] for d in saved_records))

    return {
        "demo_mode": detector.demo_mode,
        "summary": {
            "unique_damages": len(saved_records),
            "total_frames": result["total_frames"],
            "processed_frames": result["processed_frames"],
            "fps": result["fps"],
            "counts_by_type": type_summary,
            "counts_by_severity": sev_summary,
            "total_est_cost": round(sum(d["est_cost"] for d in saved_records), 2),
        },
        "detections": saved_records,
        "annotated_video_path": ann_video_rel,
        "annotated_video_url": f"{base}/{ann_video_rel}",
    }


@app.get("/reports")
def list_reports(
    request: Request,
    severity: str | None = Query(default=None),
    damage_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    sort_by: str = Query(default="timestamp"),
    order: str = Query(default="desc"),
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List detection records with optional filtering, sorting, and pagination."""
    query = _apply_report_filters(
        db.query(Detection),
        severity=severity,
        damage_type=damage_type,
        status=status,
        start_date=start_date,
        end_date=end_date,
    )

    total = query.with_entities(func.count(Detection.id)).scalar() or 0

    sort_col_map = {
        "timestamp": Detection.timestamp,
        "severity_score": Detection.severity_score,
        "est_cost": Detection.est_cost,
        "confidence": Detection.confidence,
        "id": Detection.id,
    }
    sort_col = sort_col_map.get(sort_by, Detection.timestamp)
    query = query.order_by(sort_col.asc() if order.lower() == "asc" else sort_col.desc())

    rows = query.offset(offset).limit(limit).all()
    base = _base_url(request)
    return {
        "total": total,
        "items": [detection_to_dict(r, base_url=base) for r in rows],
    }


@app.get("/reports/{report_id}")
def get_report(
    report_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Fetch a single detection record by ID."""
    record = db.query(Detection).filter(Detection.id == report_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Detection {report_id} not found.")
    return detection_to_dict(record, base_url=_base_url(request))


@app.patch("/reports/{report_id}")
def update_report_status(
    report_id: int,
    payload: StatusUpdatePayload,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Update the repair status of a detection record."""
    if payload.status not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{payload.status}'. Must be one of {VALID_STATUSES}.",
        )
    record = db.query(Detection).filter(Detection.id == report_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Detection {report_id} not found.")

    record.status = payload.status
    db.commit()
    db.refresh(record)
    return detection_to_dict(record, base_url=_base_url(request))


@app.delete("/reports/{report_id}")
def delete_report(report_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Delete a detection record by ID."""
    record = db.query(Detection).filter(Detection.id == report_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Detection {report_id} not found.")
    db.delete(record)
    db.commit()
    return {"deleted": True, "id": report_id}


@app.get("/stats")
def get_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return aggregate statistics across all stored detections."""
    return _compute_stats(db)


@app.get("/export/csv")
def export_csv(
    severity: str | None = Query(default=None),
    damage_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Export filtered detection records as a downloadable CSV file."""
    query = _apply_report_filters(
        db.query(Detection),
        severity=severity,
        damage_type=damage_type,
        status=status,
        start_date=start_date,
        end_date=end_date,
    ).order_by(Detection.timestamp.desc())

    rows = query.all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "id",
            "timestamp",
            "damage_type",
            "confidence",
            "severity_label",
            "severity_score",
            "bbox",
            "area_ratio",
            "est_cost",
            "latitude",
            "longitude",
            "source",
            "status",
            "reason",
            "image_path",
            "annotated_path",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.timestamp.isoformat() if r.timestamp else "",
                r.damage_type,
                round(float(r.confidence), 4),
                r.severity_label,
                round(float(r.severity_score), 2),
                r.bbox,
                round(float(r.area_ratio), 6),
                round(float(r.est_cost), 2),
                r.latitude if r.latitude is not None else "",
                r.longitude if r.longitude is not None else "",
                r.source,
                r.status,
                r.reason or "",
                r.image_path,
                r.annotated_path,
            ]
        )

    csv_bytes = output.getvalue().encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=road_damage_report.csv"},
    )


@app.get("/export/pdf")
def export_pdf(
    request: Request,
    severity: str | None = Query(default=None),
    damage_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> Response:
    """Generate and return a PDF inspection report with stats and top 10 priority repairs."""
    query = _apply_report_filters(
        db.query(Detection),
        severity=severity,
        damage_type=damage_type,
        status=status,
        start_date=start_date,
        end_date=end_date,
    ).order_by(Detection.severity_score.desc())

    rows = query.all()
    base = _base_url(request)
    records = [detection_to_dict(r, base_url=base) for r in rows]
    stats = _compute_stats(db)
    pdf_bytes = generate_pdf_report(records=records, stats=stats)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=road_damage_priority_report.pdf"},
    )
