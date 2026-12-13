"""SQLite database configuration, SQLAlchemy models, and session helpers."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_database_url() -> str:
    """Resolve DATABASE_URL, anchoring relative SQLite paths to the project root."""
    raw_url = os.getenv("DATABASE_URL", "sqlite:///./road_damage.db").strip()
    if raw_url.startswith("sqlite:///./"):
        rel_path = raw_url[len("sqlite:///./"):]
        return f"sqlite:///{(BASE_DIR / rel_path).as_posix()}"
    return raw_url


DATABASE_URL = _resolve_database_url()
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

VALID_STATUSES = ("Pending", "In Progress", "Repaired")
VALID_SOURCES = ("image", "video", "webcam")


class Detection(Base):
    """Database model representing a single detected road damage instance."""

    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        nullable=False,
        index=True,
    )
    damage_type = Column(String(64), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    severity_label = Column(String(16), nullable=False, index=True)
    severity_score = Column(Float, nullable=False, index=True)
    bbox = Column(String(128), nullable=False)  # JSON string "[x1, y1, x2, y2]"
    area_ratio = Column(Float, nullable=False)
    est_cost = Column(Float, nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    image_path = Column(String(512), nullable=False)
    annotated_path = Column(String(512), nullable=False)
    source = Column(String(32), default="image", nullable=False)
    status = Column(String(32), default="Pending", nullable=False, index=True)
    reason = Column(String(512), nullable=True)


def init_db() -> None:
    """Create database tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialized at %s", DATABASE_URL)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy database session and close it cleanly."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def parse_bbox(bbox_raw: str) -> list[float]:
    """Parse stored bbox string into a list of four floats [x1, y1, x2, y2]."""
    if not bbox_raw:
        return [0.0, 0.0, 0.0, 0.0]
    try:
        parsed = json.loads(bbox_raw)
        if isinstance(parsed, list) and len(parsed) == 4:
            return [float(v) for v in parsed]
    except (ValueError, TypeError):
        pass
    try:
        parts = [float(p.strip()) for p in bbox_raw.split(",")]
        if len(parts) == 4:
            return parts
    except (ValueError, TypeError):
        pass
    return [0.0, 0.0, 0.0, 0.0]


def detection_to_dict(det: Detection, base_url: str = "") -> dict[str, Any]:
    """Serialize a Detection ORM record to a JSON-friendly dictionary."""
    annotated_rel = (det.annotated_path or "").replace("\\", "/")
    image_rel = (det.image_path or "").replace("\\", "/")

    def _to_url(rel: str) -> str:
        if not rel:
            return ""
        clean = rel.lstrip("/")
        return f"{base_url.rstrip('/')}/{clean}" if base_url else f"/{clean}"

    return {
        "id": det.id,
        "timestamp": det.timestamp.isoformat() if det.timestamp else None,
        "damage_type": det.damage_type,
        "confidence": round(float(det.confidence), 4),
        "severity_label": det.severity_label,
        "severity_score": round(float(det.severity_score), 2),
        "bbox": parse_bbox(det.bbox),
        "area_ratio": round(float(det.area_ratio), 6),
        "est_cost": round(float(det.est_cost), 2),
        "latitude": det.latitude,
        "longitude": det.longitude,
        "image_path": image_rel,
        "annotated_path": annotated_rel,
        "image_url": _to_url(image_rel),
        "annotated_url": _to_url(annotated_rel),
        "source": det.source,
        "status": det.status,
        "reason": det.reason or "",
    }
