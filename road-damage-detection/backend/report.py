"""PDF inspection report generation using ReportLab."""

from __future__ import annotations

import io
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_thumbnail(record: dict[str, Any], max_w: float = 28 * mm, max_h: float = 20 * mm) -> Any:
    """Return a ReportLab Image flowable for a detection thumbnail, or fallback text."""
    for key in ("annotated_path", "image_path"):
        rel = record.get(key)
        if not rel:
            continue
        candidate = Path(rel)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.exists() and candidate.is_file():
            try:
                img = RLImage(str(candidate), width=max_w, height=max_h, kind="proportional")
                return img
            except Exception as exc:
                logger.debug("Could not embed thumbnail %s: %s", candidate, exc)
    return Paragraph("<i>No image</i>", getSampleStyleSheet()["BodyText"])


def generate_pdf_report(records: list[dict[str, Any]], stats: dict[str, Any]) -> bytes:
    """Generate a PDF report containing summary statistics and top 10 priority repairs."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Road Damage Detection Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
    )

    story: list[Any] = []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("AI-Based Road Damage Detection System", title_style))
    story.append(
        Paragraph(
            f"Inspection &amp; Priority Repair Report &bull; Generated: {generated_at}",
            subtitle_style,
        )
    )

    # 1. Summary Statistics
    story.append(Paragraph("1. Executive Summary", section_style))
    sev_counts = stats.get("counts_by_severity", {})
    total_cost = float(stats.get("total_estimated_cost", 0.0))
    most_common = str(stats.get("most_common_type", "N/A")).replace("_", " ").title()

    summary_data = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Total Detections",
            str(stats.get("total_detections", 0)),
            "Most Common Damage",
            most_common,
        ],
        [
            "High Severity",
            str(sev_counts.get("High", 0)),
            "Medium Severity",
            str(sev_counts.get("Medium", 0)),
        ],
        [
            "Low Severity",
            str(sev_counts.get("Low", 0)),
            "Est. Total Repair Cost",
            f"INR {total_cost:,.2f}",
        ],
    ]
    summary_table = Table(summary_data, colWidths=[42 * mm, 48 * mm, 45 * mm, 47 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # 2. Damage Type Breakdown
    type_counts = stats.get("counts_by_type", {})
    if type_counts:
        story.append(Paragraph("2. Damage Type Breakdown", section_style))
        type_rows = [["Damage Class", "Count"]]
        for dtype, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
            type_rows.append([dtype.replace("_", " ").title(), str(count)])
        type_table = Table(type_rows, colWidths=[95 * mm, 87 * mm])
        type_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(type_table)
        story.append(Spacer(1, 10))

    # 3. Top 10 Priority Repairs
    story.append(Paragraph("3. Top 10 Priority Repairs (Ranked by Severity Score)", section_style))
    top_records = sorted(
        records, key=lambda r: float(r.get("severity_score", 0.0)), reverse=True
    )[:10]

    if not top_records:
        story.append(Paragraph("No detection records available.", styles["Normal"]))
    else:
        priority_rows: list[list[Any]] = [
            ["#", "Thumbnail", "Damage & Reason", "Severity", "Est. Cost", "Location & Status"]
        ]
        for idx, rec in enumerate(top_records, start=1):
            thumb = _resolve_thumbnail(rec)
            dtype = str(rec.get("damage_type", "unknown")).replace("_", " ").title()
            reason = str(rec.get("reason") or "").strip()
            desc_html = f"<b>{dtype}</b>" + (f"<br/>{reason}" if reason else "")

            sev_label = str(rec.get("severity_label", "Low"))
            sev_score = float(rec.get("severity_score", 0.0))
            sev_text = f"<b>{sev_label}</b><br/>Score: {sev_score:.1f}"

            cost_val = float(rec.get("est_cost", 0.0))
            cost_text = f"INR {cost_val:,.0f}"

            lat = rec.get("latitude")
            lng = rec.get("longitude")
            gps_text = (
                f"{float(lat):.4f}, {float(lng):.4f}"
                if lat is not None and lng is not None
                else "GPS N/A"
            )
            status = str(rec.get("status", "Pending"))
            loc_status_text = f"{gps_text}<br/>Status: <b>{status}</b>"

            priority_rows.append(
                [
                    str(idx),
                    thumb,
                    Paragraph(desc_html, cell_style),
                    Paragraph(sev_text, cell_style),
                    Paragraph(cost_text, cell_style),
                    Paragraph(loc_status_text, cell_style),
                ]
            )

        prio_table = Table(
            priority_rows,
            colWidths=[8 * mm, 32 * mm, 64 * mm, 24 * mm, 24 * mm, 30 * mm],
            repeatRows=1,
        )
        prio_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("FONTSIZE", (0, 1), (0, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(prio_table)

    doc.build(story)
    return buffer.getvalue()
