"""Train and evaluate a YOLOv8s road damage detection model."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8s on Road Damage Dataset")
    parser.add_argument(
        "--data",
        type=str,
        default=str(Path(__file__).resolve().parent / "data.yaml"),
        help="Path to dataset data.yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s.pt",
        help="Base YOLOv8 checkpoint (e.g., yolov8s.pt, yolov8n.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="", help="Device: '' (auto), 'cpu', '0'")
    parser.add_argument(
        "--project",
        type=str,
        default=str(Path(__file__).resolve().parent / "runs"),
        help="Output runs directory",
    )
    parser.add_argument("--name", type=str, default="road_damage_yolov8s", help="Run name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading base model: %s", args.model)
    model = YOLO(args.model)

    train_kwargs = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    logger.info("Starting training for %d epochs (imgsz=%d, batch=%d)...", args.epochs, args.imgsz, args.batch)
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best_pt_src = save_dir / "weights" / "best.pt"
    if not best_pt_src.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_pt_src}")

    best_pt_dst = MODELS_DIR / "best.pt"
    shutil.copy2(best_pt_src, best_pt_dst)
    logger.info("Copied best weights to %s", best_pt_dst)

    # Evaluate best weights on validation split and save metrics.json
    logger.info("Evaluating best weights on validation set...")
    best_model = YOLO(str(best_pt_dst))
    val_metrics = best_model.val(data=args.data, imgsz=args.imgsz)

    box_metrics = getattr(val_metrics, "box", None)
    metrics_payload = {
        "mAP50": round(float(getattr(box_metrics, "map50", 0.0)), 4),
        "mAP50-95": round(float(getattr(box_metrics, "map", 0.0)), 4),
        "precision": round(float(getattr(box_metrics, "mp", 0.0)), 4),
        "recall": round(float(getattr(box_metrics, "mr", 0.0)), 4),
        "base_model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved evaluation metrics to %s: %s", metrics_path, metrics_payload)


if __name__ == "__main__":
    main()
