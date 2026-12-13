# Training Guide — Custom YOLOv8 Road Damage Model

This guide explains how to prepare the **RDD2022** or a **Roboflow** road damage dataset and train a custom **YOLOv8s** model on a free Google Colab GPU.

---

## Target Classes

| Class ID | Class Name | RDD2022 Code | Description |
|---|---|---|---|
| `0` | `longitudinal_crack` | `D00` | Crack parallel to road direction |
| `1` | `transverse_crack` | `D10` | Crack perpendicular to road direction |
| `2` | `alligator_crack` | `D20` | Interconnected fatigue cracking |
| `3` | `pothole` | `D40` | Bowl-shaped depression in pavement |

---

## Option A: Download from Roboflow Universe (Fastest for College Expo)

1. Go to [Roboflow Universe](https://universe.roboflow.com/) and search for **"road damage RDD2022"** or **"pothole crack detection"**.
2. Choose a dataset with **YOLOv8** export format.
3. Click **Download Dataset -> YOLOv8 -> Show Download Code** to copy your API snippet.
4. Make sure the `names:` list in `data.yaml` matches the 4 classes above (`longitudinal_crack`, `transverse_crack`, `alligator_crack`, `pothole`).

## Option B: Download Official RDD2022 Dataset

1. Download the **RDD2022** dataset (e.g., India, Japan, Czech subsets) from the official Crowddensing-based Road Damage Detection Challenge repository or Figshare mirror.
2. Convert Pascal VOC `.xml` annotations to YOLO `.txt` format, mapping:
   - `D00` -> `0`
   - `D10` -> `1`
   - `D20` -> `2`
   - `D40` -> `3`
3. Split into:
   ```text
   dataset/
   ├── images/train/
   ├── images/val/
   ├── labels/train/
   └── labels/val/
   ```

---

## Ready-to-Run Google Colab Training Notebook Cell

Open [Google Colab](https://colab.research.google.com/), set **Runtime -> Change runtime type -> T4 GPU**, and paste this cell:

```python
# 1. Install Ultralytics & Roboflow
!pip install -q ultralytics roboflow

# 2. Download a YOLOv8-formatted Road Damage dataset from Roboflow
#    Replace API_KEY, WORKSPACE, PROJECT, and VERSION with your Roboflow details
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
dataset = project.version(1).download("yolov8")

# 3. Train YOLOv8s on GPU
from ultralytics import YOLO
import json, shutil
from pathlib import Path

model = YOLO("yolov8s.pt")
results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="road_damage_yolov8s"
)

# 4. Evaluate and export best.pt + metrics.json
best_pt = Path(results.save_dir) / "weights" / "best.pt"
shutil.copy2(best_pt, "best.pt")

val_model = YOLO("best.pt")
val_res = val_model.val(data=f"{dataset.location}/data.yaml", imgsz=640)

metrics = {
    "mAP50": round(float(val_res.box.map50), 4),
    "mAP50-95": round(float(val_res.box.map), 4),
    "precision": round(float(val_res.box.mp), 4),
    "recall": round(float(val_res.box.mr), 4),
    "epochs": 50,
    "imgsz": 640
}
Path("metrics.json").write_text(json.dumps(metrics, indent=2))
print("Saved metrics:", metrics)

# 5. Download best.pt and metrics.json to your laptop
from google.colab import files
files.download("best.pt")
files.download("metrics.json")
```

After downloading `best.pt` and `metrics.json`, place both files inside your local `models/` directory:

```text
road-damage-detection/models/best.pt
road-damage-detection/models/metrics.json
```

Restart the FastAPI backend—the dashboard will automatically leave Demo Mode and display your real validation metrics on the **About** page!

---

## Local Training Command (if you have a local NVIDIA GPU)

```bash
python training/train.py --data training/data.yaml --epochs 50 --imgsz 640 --batch 16
```
