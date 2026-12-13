"""Streamlit multi-page dashboard for AI-Based Road Damage Detection System."""

from __future__ import annotations

import base64
import io
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import folium
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from folium.plugins import HeatMap, MarkerCluster
from PIL import ExifTags, Image
from streamlit_folium import st_folium

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

DAMAGE_TYPES = [
    "pothole",
    "alligator_crack",
    "transverse_crack",
    "longitudinal_crack",
]
SEVERITY_LEVELS = ["High", "Medium", "Low"]
STATUS_OPTIONS = ["Pending", "In Progress", "Repaired"]

SEVERITY_HEX = {
    "Low": "#22C55E",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}

st.set_page_config(
    page_title="RoadWatch AI — Road Damage Detection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-theme friendly custom CSS
st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 10px;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .badge-Low { background-color: #16A34A; }
    .badge-Medium { background-color: #D97706; }
    .badge-High { background-color: #DC2626; }
    .priority-row {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# API Helpers
# ------------------------------------------------------------------------------


def api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 15) -> Any:
    resp = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_get_bytes(path: str, params: dict[str, Any] | None = None, timeout: int = 30) -> bytes:
    resp = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def _extract_exif_gps_local(image_bytes: bytes) -> tuple[float | None, float | None]:
    """Read GPS coordinates from image EXIF metadata on the client side for immediate UI display."""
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
        if not (lat_dms and lng_dms):
            return None, None

        def _conv(dms: Any, ref: str) -> float:
            val = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
            if str(ref).upper() in ("S", "W"):
                val = -val
            return round(val, 6)

        return _conv(lat_dms, lat_ref), _conv(lng_dms, lng_ref)
    except Exception:
        return None, None


def _severity_badge_html(label: str) -> str:
    safe = label if label in SEVERITY_LEVELS else "Low"
    return f'<span class="badge badge-{safe}">{safe}</span>'


def _image_to_base64_uri(rel_path: str) -> str | None:
    """Convert a local workspace image path to a base64 data URI for Folium popups."""
    if not rel_path:
        return None
    full = Path(rel_path)
    if not full.is_absolute():
        full = BASE_DIR / rel_path
    if not full.exists() or not full.is_file():
        return None
    try:
        data = full.read_bytes()
        encoded = base64.b64encode(data).decode("ascii")
        ext = full.suffix.lower().lstrip(".") or "jpeg"
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        return f"data:image/{mime};base64,{encoded}"
    except Exception:
        return None


def _render_detection_table(detections: list[dict[str, Any]]) -> None:
    """Render detected road damages with color-coded severity badges."""
    if not detections:
        st.info("No road damages detected at the current confidence threshold.")
        return

    rows_html = []
    for i, det in enumerate(detections, start=1):
        dtype = det["damage_type"].replace("_", " ").title()
        badge = _severity_badge_html(det["severity_label"])
        conf = f"{float(det['confidence']) * 100:.1f}%"
        score = f"{float(det['severity_score']):.2f}"
        cost = f"₹{float(det['est_cost']):,.0f}"
        reason = det.get("reason", "")
        rows_html.append(
            f"<tr>"
            f"<td style='padding:8px;'>{i}</td>"
            f"<td style='padding:8px;'><b>{dtype}</b></td>"
            f"<td style='padding:8px;'>{badge}</td>"
            f"<td style='padding:8px;'>{score}</td>"
            f"<td style='padding:8px;'>{conf}</td>"
            f"<td style='padding:8px;'>{cost}</td>"
            f"<td style='padding:8px;color:#CBD5E1;'>{reason}</td>"
            f"</tr>"
        )

    table_html = (
        "<table style='width:100%;border-collapse:collapse;background:#0F172A;"
        "border:1px solid #334155;border-radius:8px;overflow:hidden;'>"
        "<thead><tr style='background:#1E293B;text-align:left;color:#94A3B8;'>"
        "<th style='padding:8px;'>#</th>"
        "<th style='padding:8px;'>Damage Type</th>"
        "<th style='padding:8px;'>Severity</th>"
        "<th style='padding:8px;'>Score</th>"
        "<th style='padding:8px;'>Confidence</th>"
        "<th style='padding:8px;'>Est. Cost</th>"
        "<th style='padding:8px;'>Explanation</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# Sidebar & Health Check
# ------------------------------------------------------------------------------

st.sidebar.title("🛣️ RoadWatch AI")
st.sidebar.caption("AI-Based Road Damage Detection")

page = st.sidebar.radio(
    "Navigation",
    ["Detect", "Dashboard", "Map", "Reports", "Priority List", "About"],
)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
    help="Adjust minimum YOLO detection confidence.",
)

health_data: dict[str, Any] | None = None
backend_online = False
try:
    health_data = api_get("/health", timeout=5)
    backend_online = True
except Exception as exc:
    st.error(
        f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
        f"Please start the backend server (`uvicorn backend.main:app --port 8000`). Details: {exc}"
    )

if backend_online and health_data:
    if health_data.get("demo_mode", False):
        st.warning(
            "⚠️ **Demo mode: custom road damage model not loaded** — "
            "falling back to generic `yolov8n.pt` + demo road-anomaly detection. "
            "Place trained weights at `models/best.pt` to switch to production inference."
        )
    else:
        st.sidebar.success("Custom model loaded (`models/best.pt`)")


# ------------------------------------------------------------------------------
# Page 1: Detect
# ------------------------------------------------------------------------------


def render_detect_page() -> None:
    st.header("🔍 Road Damage Detection")
    st.write(
        "Upload a road image, process a road survey video with ByteTrack deduplication, "
        "or capture directly from your webcam."
    )

    input_mode = st.radio(
        "Input Source",
        ["Image Upload", "Video Upload", "Webcam Capture"],
        horizontal=True,
    )

    col_gps1, col_gps2, col_gps3 = st.columns([1, 1, 1])
    with col_gps1:
        use_gps = st.checkbox("Attach GPS coordinates", value=True)
    with col_gps2:
        manual_lat = st.number_input(
            "Latitude",
            value=17.4435,
            format="%.6f",
            disabled=not use_gps,
        )
    with col_gps3:
        manual_lng = st.number_input(
            "Longitude",
            value=78.3772,
            format="%.6f",
            disabled=not use_gps,
        )

    if input_mode == "Image Upload":
        uploaded_img = st.file_uploader(
            "Upload Road Image (JPG, PNG, WEBP, BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if uploaded_img is not None:
            img_bytes = uploaded_img.getvalue()
            exif_lat, exif_lng = _extract_exif_gps_local(img_bytes)
            if exif_lat is not None and exif_lng is not None:
                st.info(
                    f"📍 EXIF GPS detected in image: **{exif_lat:.6f}, {exif_lng:.6f}** "
                    "(will be used automatically if manual GPS is disabled or left unchanged)."
                )

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Original Image")
                st.image(img_bytes, width="stretch")

            if st.button("Run Road Damage Detection", type="primary"):
                with st.spinner("Running YOLOv8 detection and severity scoring..."):
                    lat_val = exif_lat if exif_lat is not None else (manual_lat if use_gps else None)
                    lng_val = exif_lng if exif_lng is not None else (manual_lng if use_gps else None)
                    data: dict[str, Any] = {"confidence": str(conf_threshold), "source": "image"}
                    if lat_val is not None and lng_val is not None:
                        data["lat"] = str(lat_val)
                        data["lng"] = str(lng_val)

                    try:
                        resp = requests.post(
                            f"{BACKEND_URL}/detect/image",
                            files={
                                "file": (
                                    uploaded_img.name,
                                    img_bytes,
                                    uploaded_img.type or "image/jpeg",
                                )
                            },
                            data=data,
                            timeout=60,
                        )
                        resp.raise_for_status()
                        result = resp.json()
                        st.session_state["last_image_result"] = result
                    except Exception as exc:
                        st.error(f"Detection failed: {exc}")
                        return

            result = st.session_state.get("last_image_result")
            if result:
                with c2:
                    st.subheader("Annotated Detection Result")
                    ann_local = BASE_DIR / result["annotated_path"]
                    if ann_local.exists():
                        st.image(str(ann_local), width="stretch")
                    else:
                        st.image(result["annotated_image_url"], width="stretch")

                st.subheader(
                    f"Detected Damages ({result['count']}) — "
                    f"Est. Repair Total: ₹{result['total_est_cost']:,.0f}"
                )
                _render_detection_table(result["detections"])

    elif input_mode == "Video Upload":
        uploaded_vid = st.file_uploader(
            "Upload Road Survey Video (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        frame_skip = st.slider(
            "Process every Nth frame (higher = faster on CPU)",
            min_value=1,
            max_value=5,
            value=2,
        )
        if uploaded_vid is not None and st.button("Analyze Video with ByteTrack", type="primary"):
            with st.spinner("Processing video frames and deduplicating tracks..."):
                data = {
                    "confidence": str(conf_threshold),
                    "frame_skip": str(frame_skip),
                }
                if use_gps:
                    data["lat"] = str(manual_lat)
                    data["lng"] = str(manual_lng)
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/detect/video",
                        files={
                            "file": (
                                uploaded_vid.name,
                                uploaded_vid.getvalue(),
                                uploaded_vid.type or "video/mp4",
                            )
                        },
                        data=data,
                        timeout=300,
                    )
                    resp.raise_for_status()
                    st.session_state["last_video_result"] = resp.json()
                except Exception as exc:
                    st.error(f"Video analysis failed: {exc}")
                    return

        vid_result = st.session_state.get("last_video_result")
        if vid_result:
            summary = vid_result["summary"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique Damages Logged", summary["unique_damages"])
            m2.metric("Frames Processed", f"{summary['processed_frames']} / {summary['total_frames']}")
            m3.metric("Video FPS", summary["fps"])
            m4.metric("Est. Repair Cost", f"₹{summary['total_est_cost']:,.0f}")

            ann_vid_local = BASE_DIR / vid_result["annotated_video_path"]
            if ann_vid_local.exists():
                vid_bytes = ann_vid_local.read_bytes()
                st.video(vid_bytes)
                st.download_button(
                    "Download Annotated Video",
                    data=vid_bytes,
                    file_name=ann_vid_local.name,
                    mime="video/mp4",
                )

            st.subheader("Unique Tracked Damages (Deduplicated)")
            _render_detection_table(vid_result["detections"])

    else:  # Webcam Capture
        cam_photo = st.camera_input("Capture road surface via webcam")
        if cam_photo is not None:
            cam_bytes = cam_photo.getvalue()
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Captured Frame")
                st.image(cam_bytes, width="stretch")

            with st.spinner("Detecting road damages from webcam capture..."):
                data = {"confidence": str(conf_threshold), "source": "webcam"}
                if use_gps:
                    data["lat"] = str(manual_lat)
                    data["lng"] = str(manual_lng)
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/detect/image",
                        files={"file": ("webcam.jpg", cam_bytes, "image/jpeg")},
                        data=data,
                        timeout=60,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                except Exception as exc:
                    st.error(f"Webcam detection failed: {exc}")
                    return

            with c2:
                st.subheader("Annotated Output")
                ann_local = BASE_DIR / result["annotated_path"]
                if ann_local.exists():
                    st.image(str(ann_local), width="stretch")

            st.subheader(f"Detected Damages ({result['count']})")
            _render_detection_table(result["detections"])


# ------------------------------------------------------------------------------
# Page 2: Dashboard
# ------------------------------------------------------------------------------


def render_dashboard_page() -> None:
    st.header("📊 Analytics Dashboard")
    try:
        stats = api_get("/stats")
    except Exception as exc:
        st.error(f"Could not fetch stats: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Detections", f"{stats['total_detections']:,}"),
        (c2, "High-Severity Count", f"{stats['high_severity_count']:,}"),
        (
            c3,
            "Most Common Damage",
            str(stats["most_common_type"]).replace("_", " ").title(),
        ),
        (c4, "Est. Total Repair Cost", f"₹{stats['total_estimated_cost']:,.0f}"),
    ]
    for col, label, val in cards:
        col.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{val}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if stats["total_detections"] == 0:
        st.info("No records found yet. Upload an image/video or run `python seed_demo_data.py`.")
        return

    col_left, col_right = st.columns(2)

    with col_left:
        type_counts = stats.get("counts_by_type", {})
        df_types = pd.DataFrame(
            [
                {"Damage Type": k.replace("_", " ").title(), "Count": v}
                for k, v in type_counts.items()
            ]
        )
        fig_pie = px.pie(
            df_types,
            names="Damage Type",
            values="Count",
            hole=0.42,
            title="Damage Types Distribution",
            template="plotly_dark",
        )
        fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pie, width="stretch")

    with col_right:
        sev_counts = stats.get("counts_by_severity", {})
        df_sev = pd.DataFrame(
            [
                {"Severity": lvl, "Count": sev_counts.get(lvl, 0)}
                for lvl in ["Low", "Medium", "High"]
            ]
        )
        fig_bar = px.bar(
            df_sev,
            x="Severity",
            y="Count",
            color="Severity",
            color_discrete_map=SEVERITY_HEX,
            title="Severity Distribution",
            template="plotly_dark",
        )
        fig_bar.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_bar, width="stretch")

    daily = stats.get("detections_per_day", [])
    if daily:
        df_daily = pd.DataFrame(daily)
        fig_line = px.line(
            df_daily,
            x="date",
            y="count",
            markers=True,
            title="Detections Over Time",
            labels={"date": "Date", "count": "Detections"},
            template="plotly_dark",
        )
        fig_line.update_traces(line_color="#38BDF8", marker_size=7)
        fig_line.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_line, width="stretch")


# ------------------------------------------------------------------------------
# Page 3: Map
# ------------------------------------------------------------------------------


def render_map_page() -> None:
    st.header("🗺️ Geospatial Damage Map")
    try:
        payload = api_get("/reports", params={"limit": 1000})
        items = payload.get("items", [])
    except Exception as exc:
        st.error(f"Could not fetch reports for map: {exc}")
        return

    geo_items = [
        item
        for item in items
        if item.get("latitude") is not None and item.get("longitude") is not None
    ]

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        use_cluster = st.toggle("Enable Marker Clustering", value=True)
    with ctrl2:
        show_heatmap = st.toggle("Show Severity Heatmap", value=False)
    with ctrl3:
        sev_filter = st.multiselect(
            "Severity Filter",
            SEVERITY_LEVELS,
            default=SEVERITY_LEVELS,
        )

    filtered = [i for i in geo_items if i["severity_label"] in sev_filter]

    if not filtered:
        st.info("No geolocated detections match the selected filter.")
        center = [17.3850, 78.4867]
    else:
        center = [
            sum(float(i["latitude"]) for i in filtered) / len(filtered),
            sum(float(i["longitude"]) for i in filtered) / len(filtered),
        ]

    fmap = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap")

    folium_color_map = {"Low": "green", "Medium": "orange", "High": "red"}
    sev_weight_map = {"Low": 0.35, "Medium": 0.65, "High": 1.0}

    if show_heatmap and filtered:
        heat_data = [
            [
                float(i["latitude"]),
                float(i["longitude"]),
                sev_weight_map.get(i["severity_label"], 0.5),
            ]
            for i in filtered
        ]
        HeatMap(heat_data, radius=22, blur=16, min_opacity=0.35).add_to(fmap)

    target_layer: Any = MarkerCluster().add_to(fmap) if use_cluster else fmap

    for item in filtered:
        lat = float(item["latitude"])
        lng = float(item["longitude"])
        sev = item["severity_label"]
        dtype = item["damage_type"].replace("_", " ").title()
        dt_str = (item.get("timestamp") or "")[:16].replace("T", " ")

        thumb_uri = _image_to_base64_uri(item.get("annotated_path") or item.get("image_path") or "")
        img_tag = (
            f'<img src="{thumb_uri}" style="width:190px;height:120px;object-fit:cover;'
            f'border-radius:6px;margin-bottom:6px;"/><br/>'
            if thumb_uri
            else ""
        )
        popup_html = (
            f"<div style='font-family:sans-serif;width:205px;'>"
            f"{img_tag}"
            f"<b>{dtype}</b><br/>"
            f"Severity: <b>{sev}</b> (Score: {item['severity_score']})<br/>"
            f"Est. Cost: ₹{float(item['est_cost']):,.0f}<br/>"
            f"Status: {item['status']}<br/>"
            f"Date: {dt_str}"
            f"</div>"
        )
        folium.Marker(
            location=[lat, lng],
            popup=folium.Popup(popup_html, max_width=230),
            tooltip=f"{dtype} ({sev})",
            icon=folium.Icon(color=folium_color_map.get(sev, "blue"), icon="info-sign"),
        ).add_to(target_layer)

    st_folium(fmap, width=None, height=580, returned_objects=[])
    st.caption(f"Showing {len(filtered)} geolocated road damage markers.")


# ------------------------------------------------------------------------------
# Page 4: Reports
# ------------------------------------------------------------------------------


def render_reports_page() -> None:
    st.header("📋 Detection Reports & Management")

    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        sev = st.selectbox("Severity", ["All"] + SEVERITY_LEVELS)
    with f2:
        dtype = st.selectbox("Damage Type", ["All"] + DAMAGE_TYPES)
    with f3:
        status_f = st.selectbox("Status", ["All"] + STATUS_OPTIONS)
    with f4:
        start_d = st.date_input("From Date", value=date.today() - timedelta(days=30))
    with f5:
        end_d = st.date_input("To Date", value=date.today())

    params: dict[str, Any] = {
        "limit": 500,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
    }
    if sev != "All":
        params["severity"] = sev
    if dtype != "All":
        params["damage_type"] = dtype
    if status_f != "All":
        params["status"] = status_f

    try:
        data = api_get("/reports", params=params)
        items = data.get("items", [])
    except Exception as exc:
        st.error(f"Could not load reports: {exc}")
        return

    # Export buttons
    exp1, exp2, _ = st.columns([1, 1, 3])
    export_params = {k: v for k, v in params.items() if k != "limit"}
    with exp1:
        try:
            csv_bytes = api_get_bytes("/export/csv", params=export_params)
            st.download_button(
                "⬇️ Download CSV",
                data=csv_bytes,
                file_name="road_damage_report.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"CSV export error: {exc}")

    with exp2:
        try:
            pdf_bytes = api_get_bytes("/export/pdf", params=export_params)
            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name="road_damage_priority_report.pdf",
                mime="application/pdf",
            )
        except Exception as exc:
            st.error(f"PDF export error: {exc}")

    if not items:
        st.info("No detection records match the current filters.")
        return

    df = pd.DataFrame(items)
    display_cols = [
        "id",
        "timestamp",
        "damage_type",
        "severity_label",
        "severity_score",
        "confidence",
        "est_cost",
        "status",
        "source",
        "latitude",
        "longitude",
    ]
    st.dataframe(df[display_cols], width="stretch", hide_index=True)

    st.subheader("Update Status or Delete Record")
    record_ids = [item["id"] for item in items]
    selected_id = st.selectbox(
        "Select Detection ID",
        record_ids,
        format_func=lambda rid: next(
            (
                f"#{r['id']} — {r['damage_type'].replace('_', ' ').title()} "
                f"({r['severity_label']}, {r['status']})"
                for r in items
                if r["id"] == rid
            ),
            str(rid),
        ),
    )

    selected_rec = next(r for r in items if r["id"] == selected_id)
    act1, act2, act3 = st.columns([2, 1, 1])
    with act1:
        new_status = st.selectbox(
            "New Status",
            STATUS_OPTIONS,
            index=STATUS_OPTIONS.index(selected_rec["status"])
            if selected_rec["status"] in STATUS_OPTIONS
            else 0,
        )
    with act2:
        st.write("")
        st.write("")
        if st.button("Update Status", type="primary"):
            try:
                resp = requests.patch(
                    f"{BACKEND_URL}/reports/{selected_id}",
                    json={"status": new_status},
                    timeout=10,
                )
                resp.raise_for_status()
                st.success(f"Updated record #{selected_id} to '{new_status}'.")
                st.rerun()
            except Exception as exc:
                st.error(f"Update failed: {exc}")
    with act3:
        st.write("")
        st.write("")
        if st.button("Delete Record"):
            try:
                resp = requests.delete(f"{BACKEND_URL}/reports/{selected_id}", timeout=10)
                resp.raise_for_status()
                st.success(f"Deleted record #{selected_id}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Delete failed: {exc}")


# ------------------------------------------------------------------------------
# Page 5: Priority List
# ------------------------------------------------------------------------------


def render_priority_page() -> None:
    st.header("🚨 Priority Repair Queue")
    st.write("Damages ranked by explainable severity score for municipal repair scheduling.")

    only_open = st.checkbox("Hide already 'Repaired' items", value=True)
    try:
        data = api_get(
            "/reports",
            params={"sort_by": "severity_score", "order": "desc", "limit": 200},
        )
        items = data.get("items", [])
    except Exception as exc:
        st.error(f"Could not fetch priority list: {exc}")
        return

    if only_open:
        items = [i for i in items if i["status"] != "Repaired"]

    if not items:
        st.success("All road damages are repaired or no records exist!")
        return

    for rank, item in enumerate(items[:25], start=1):
        c_thumb, c_info, c_action = st.columns([1.2, 3.3, 1.3])
        with c_thumb:
            thumb_path = BASE_DIR / (item.get("annotated_path") or item.get("image_path") or "")
            if thumb_path.exists() and thumb_path.is_file():
                st.image(str(thumb_path), width="stretch")
            else:
                st.caption("No thumbnail")
        with c_info:
            dtype = item["damage_type"].replace("_", " ").title()
            badge = _severity_badge_html(item["severity_label"])
            st.markdown(
                f"#### #{rank} — {dtype} {badge}",
                unsafe_allow_html=True,
            )
            st.write(
                f"**Severity Score:** {item['severity_score']:.2f} | "
                f"**Confidence:** {float(item['confidence']) * 100:.1f}% | "
                f"**Est. Cost:** ₹{float(item['est_cost']):,.0f}"
            )
            if item.get("reason"):
                st.caption(f"Reason: {item['reason']}")
            lat, lng = item.get("latitude"), item.get("longitude")
            gps_txt = f"{lat:.5f}, {lng:.5f}" if lat is not None and lng is not None else "N/A"
            st.caption(f"ID #{item['id']} • GPS: {gps_txt} • Status: {item['status']}")
        with c_action:
            if item["status"] != "In Progress" and st.button(
                "Mark In Progress", key=f"prog_{item['id']}"
            ):
                requests.patch(
                    f"{BACKEND_URL}/reports/{item['id']}",
                    json={"status": "In Progress"},
                    timeout=10,
                )
                st.rerun()
            if item["status"] != "Repaired" and st.button(
                "Mark Repaired", key=f"rep_{item['id']}"
            ):
                requests.patch(
                    f"{BACKEND_URL}/reports/{item['id']}",
                    json={"status": "Repaired"},
                    timeout=10,
                )
                st.rerun()
        st.divider()


# ------------------------------------------------------------------------------
# Page 6: About
# ------------------------------------------------------------------------------


def render_about_page() -> None:
    st.header("ℹ️ About the System")
    st.markdown(
        """
        ### End-to-End Pipeline
        1. **Input Ingestion**: Road images, survey videos, or live webcam frames (plus EXIF/manual GPS).
        2. **YOLOv8 Detection & ByteTrack**: Identifies 4 RDD2022 road damage classes (`longitudinal_crack`, `transverse_crack`, `alligator_crack`, `pothole`) and deduplicates video frames via ByteTrack IDs.
        3. **Explainable Severity Scoring**:
           ```
           area_ratio = bbox_area / image_area
           score = (class_weight * area_ratio * 100) + (confidence * 5) + count_bonus
           ```
           - **Class Weights**: `pothole = 3.0`, `alligator_crack = 2.5`, `transverse_crack = 1.5`, `longitudinal_crack = 1.0`
           - **Count Bonus**: `+2` for 3–5 damages in frame, `+5` for 6+ damages
           - **Severity Thresholds**: `Low` (< 5.0), `Medium` (5.0 – 12.0), `High` (> 12.0)
        4. **Storage & Reporting**: SQLite database via SQLAlchemy, Folium GIS mapping, Plotly analytics, and ReportLab PDF export.
        """
    )

    st.subheader("Model Evaluation Metrics")
    try:
        metrics_resp = api_get("/metrics")
        if metrics_resp.get("available") and metrics_resp.get("metrics"):
            m = metrics_resp["metrics"]
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("mAP@50", f"{float(m.get('mAP50', 0.0)):.3f}")
            mc2.metric("mAP@50-95", f"{float(m.get('mAP50-95', 0.0)):.3f}")
            mc3.metric("Precision", f"{float(m.get('precision', 0.0)):.3f}")
            mc4.metric("Recall", f"{float(m.get('recall', 0.0)):.3f}")
        else:
            st.info(
                "No `models/metrics.json` found yet. Run `python training/train.py` after preparing a dataset "
                "to populate real validation metrics."
            )
    except Exception as exc:
        st.warning(f"Unable to query `/metrics`: {exc}")

    st.subheader("Known Limitations")
    st.markdown(
        """
        - **Camera perspective & scale**: Repair cost estimation assumes a fixed `100 px = 1 meter` scale unless calibrated for a dashcam mounting height.
        - **Lighting & weather**: Nighttime glare, heavy rain, or shadows can reduce crack contrast.
        - **Demo mode fallback**: Without a custom `models/best.pt` trained on RDD2022, the app uses generic `yolov8n.pt` + heuristic fallback for demonstration purposes.
        """
    )


# ------------------------------------------------------------------------------
# Router
# ------------------------------------------------------------------------------

if page == "Detect":
    render_detect_page()
elif page == "Dashboard":
    render_dashboard_page()
elif page == "Map":
    render_map_page()
elif page == "Reports":
    render_reports_page()
elif page == "Priority List":
    render_priority_page()
elif page == "About":
    render_about_page()
