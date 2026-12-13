# AI-Based Road Damage Detection System (RoadWatch AI)

An end-to-end computer vision and geospatial analytics web application for detecting, scoring, mapping, and prioritizing road surface damages using **YOLOv8**, **ByteTrack**, **FastAPI**, **SQLite**, and **Streamlit**. Built to run locally on a laptop for live demos and college expos.

---

## Key Features

- **Multi-Source Detection**: Detect road damages from uploaded **images**, **survey videos** (with **ByteTrack** object deduplication), or **live webcam captures**.
- **4 Road Damage Classes (RDD2022 Convention)**:
  - `longitudinal_crack` (`D00`)
  - `transverse_crack` (`D10`)
  - `alligator_crack` (`D20`)
  - `pothole` (`D40`)
- **Graceful Demo Mode**: If `models/best.pt` is not present, the system automatically falls back to generic `yolov8n.pt` (+ demo anomaly fallback) and displays a clear warning banner without crashing.
- **Explainable Severity Scoring & Cost Estimation**: Combines damage class weight, bounding-box area ratio, detection confidence, and multi-damage cluster bonuses into `Low` / `Medium` / `High` severity labels, an INR repair cost estimate, and a human-readable explanation.
- **Geospatial GIS Map**: Interactive Folium map with severity color-coded markers, image thumbnail popups, marker clustering, and severity heatmap toggle (auto-reads EXIF GPS from photos when available).
- **Repair Management & Exports**: Filterable reports table, status updates (`Pending` -> `In Progress` -> `Repaired`), CSV export, and ReportLab PDF priority repair reports with embedded thumbnails.

---

## System Architecture

```text
+-------------------------------------------------------------------------+
|                        Streamlit Dashboard (:8501)                      |
|  [Detect]   [Dashboard]   [Map (Folium)]   [Reports]   [Priority] [About]|
+------------------------------------+------------------------------------+
                                     | HTTP / REST + Multipart Upload
                                     v
+-------------------------------------------------------------------------+
|                         FastAPI Backend (:8000)                         |
|  /detect/image   /detect/video   /reports   /stats   /export/{csv,pdf}  |
+--------+-------------------+-------------------+------------------------+
         |                   |                   |
         v                   v                   v
+----------------+  +------------------+  +---------------+
| detector.py    |  | tracker.py       |  | report.py     |
| YOLOv8 +       |  | ByteTrack Video  |  | ReportLab PDF |
| Demo Fallback  |  | Deduplication    |  | w/ Thumbnails |
+--------+-------+  +--------+---------+  +-------+-------+
         |                   |                    |
         +-------------------+                    |
                             v                    |
                    +------------------+          |
                    | severity.py      |          |
                    | Explainable Score|          |
                    | & Cost Estimate  |          |
                    +--------+---------+          |
                             |                    |
                             v                    v
                    +------------------------------------+
                    | SQLite (road_damage.db)            |
                    | via SQLAlchemy ORM                 |
                    +------------------------------------+
```

---

## Project Structure

```text
road-damage-detection/
├── backend/
│   ├── main.py             # FastAPI app and REST endpoints
│   ├── detector.py         # YOLOv8 loading, inference & demo fallback
│   ├── severity.py         # Explainable severity scoring & repair cost model
│   ├── database.py         # SQLAlchemy ORM model & SQLite session
│   ├── tracker.py          # Video processing with ByteTrack deduplication
│   └── report.py           # ReportLab PDF priority report generator
├── dashboard/
│   └── app.py              # Streamlit 6-page dark-theme dashboard
├── training/
│   ├── train.py            # YOLOv8s training & evaluation script
│   ├── data.yaml           # Dataset config template
│   └── README_TRAINING.md  # RDD2022 / Roboflow + Google Colab guide
├── models/                 # Place custom best.pt & metrics.json here
├── uploads/                # Uploaded raw images/videos
├── outputs/                # Annotated images, videos & thumbnails
├── seed_demo_data.py       # Seeds 60 realistic Hyderabad road damage records
├── requirements.txt        # Pinned Python dependencies
├── .env.example            # Environment configuration template
├── run.bat                 # Windows launcher (FastAPI + Streamlit)
├── run.sh                  # macOS/Linux launcher (FastAPI + Streamlit)
└── README.md
```

---

## Setup & Installation

**Prerequisites**: Python 3.10+

```bash
# 1. Navigate into the project directory
cd road-damage-detection

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment template (optional)
cp .env.example .env
```

---

## How to Run

### 1. Seed Demo Data (Recommended for First Run)
Populates `road_damage.db` with 60 realistic road damage records scattered across Hyderabad, India over the last 30 days:

```bash
python seed_demo_data.py
```

### 2. Launch Backend + Dashboard

- **Windows**: Double-click `run.bat` or run:
  ```bat
  run.bat
  ```
- **macOS / Linux**:
  ```bash
  chmod +x run.sh
  ./run.sh
  ```
- **Or run manually in two terminals**:
  ```bash
  # Terminal 1 (Backend API on port 8000)
  python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

  # Terminal 2 (Streamlit UI on port 8501)
  python -m streamlit run dashboard/app.py --server.port 8501
  ```

Open:
- **Dashboard**: http://localhost:8501
- **Interactive API Docs (Swagger)**: http://localhost:8000/docs

---

## How to Train the Custom Model

1. Follow step-by-step instructions in [training/README_TRAINING.md](training/README_TRAINING.md) to download **RDD2022** or a **Roboflow** dataset and train **YOLOv8s** on a free Google Colab T4 GPU.
2. Or train locally if you have a GPU:
   ```bash
   python training/train.py --data training/data.yaml --epochs 50 --imgsz 640 --batch 16
   ```
3. Place the exported `best.pt` and `metrics.json` inside `models/` and restart the backend.

---

## Backend API Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, model path, and demo-mode flag |
| `GET` | `/metrics` | Validation metrics from `models/metrics.json` |
| `POST` | `/detect/image` | Upload image (`file`), optional `lat`, `lng`, `confidence`, `source` |
| `POST` | `/detect/video` | Upload video (`file`) with ByteTrack deduplication |
| `GET` | `/reports` | Filterable list (`severity`, `damage_type`, `status`, `start_date`, `end_date`) |
| `GET` | `/reports/{id}` | Fetch single detection record |
| `PATCH` | `/reports/{id}` | Update repair status (`Pending`, `In Progress`, `Repaired`) |
| `DELETE` | `/reports/{id}` | Delete a detection record |
| `GET` | `/stats` | Totals, breakdown by type/severity/status, and daily counts |
| `GET` | `/export/csv` | Download filtered records as CSV |
| `GET` | `/export/pdf` | Download ReportLab PDF with stats & top 10 priority repairs |

---

## College Expo Demo Script (5-Minute Walkthrough)

1. **Start on the `Dashboard` page**: Show the 4 KPI cards (Total Detections, High Severity, Most Common Damage, Est. Repair Cost) and the Plotly charts over the 60 seeded Hyderabad records.
2. **Open the `Map` page**: Zoom around Hyderabad clusters, click a red marker to show the embedded road thumbnail popup, and toggle the **Severity Heatmap** on to highlight damage hotspots.
3. **Switch to `Detect` -> `Image Upload`**: Upload a local road pothole/crack photo, adjust the confidence slider, click **Run Road Damage Detection**, and walk judges through the side-by-side bounding box output and the explainable severity reason string.
4. **Show `Detect` -> `Video Upload`** (or play a short 5-second clip): Explain how **ByteTrack** assigns a persistent track ID so a single pothole appearing across 100 frames is logged only once in the database.
5. **Open `Priority List` and `Reports`**: Mark a top-priority item as `In Progress`, then click **Download PDF Report** to show the municipal-ready PDF with thumbnails and cost estimates.
6. **Finish on `About`**: Explain the severity scoring formula (`area_ratio`, `class_weight`, `confidence`, `count_bonus`) and show how `models/metrics.json` surfaces validation accuracy.

---

## Limitations & Future Work

- **Limitations**:
  - Repair cost estimation uses a fixed pixel-to-meter assumption (`100 px = 1 m`) rather than camera extrinsic calibration.
  - Severe night glare, water puddles, or heavy shadows can affect crack segmentation contrast.
  - Without a custom `models/best.pt`, the app runs in Demo Mode (`yolov8n.pt` + heuristic fallback).
- **Future Work**:
  - Depth estimation (monocular depth / stereo camera) for true pothole volume estimation.
  - Automated municipal alerts (Telegram / WhatsApp / Email webhooks) when High-severity potholes are detected.
  - Edge deployment on Raspberry Pi / Jetson Nano mounted on municipal patrol vehicles with live GPS receivers.
