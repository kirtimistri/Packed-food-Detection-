"""Download the closest public datasets for the 3 detection classes.

These are NOT pre-annotated with the interaction classes
(hand_holding_packed_food / hand_holding_food_tray) — they provide raw
images + component annotations to merge/re-label in Roboflow:

  1. Food Tray Detection (Roboflow Universe, 214 images)   -> tray component
  2. Hand Detection Dataset (Kaggle, VOC/YOLO format)      -> hand component
  3. Iranian Snack & Chips Detection (Kaggle, YOLO format) -> packed_food component

NOTE: the Roboflow tray dataset exports its labels as segmentation polygons
(class x1 y1 x2 y2 ...). Your pipeline (train.py) is detection-only, so convert
them to bboxes first: for each label line compute the min/max of the polygon
points -> 'class cx cy w h'. This was already done for the current download.

Requirements:
  - Roboflow API key: app.roboflow.com -> Settings -> API Keys (free).
    Provide via ROBOFLOW_API_KEY env var or --roboflow-key.
  - Kaggle credentials: kaggle.com -> Settings -> API -> Create New Token,
    then either place kaggle.json in ~/.kaggle/ or set KAGGLE_USERNAME and
    KAGGLE_KEY env vars.

Usage:
    export ROBOFLOW_API_KEY=xxxx
    export KAGGLE_USERNAME=xxxx
    export KAGGLE_KEY=xxxx
    python scripts/download_external_datasets.py
    python scripts/download_external_datasets.py --skip-roboflow --skip-kaggle
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "external_data"

# Roboflow Universe project (workspace slug, project id, best-effort version)
RF_WORKSPACE = "georges-workspace"
RF_PROJECT = "food-tray-detection"
RF_FORMAT = "yolov8"

KAGGLE_DATASETS = {
    "kaggle_hands": "nomihsa965/hand-detection-dataset-vocyolo-format",
    "kaggle_snacks": "halfbloodhamed/iranian-snack-and-chips-detection-yolo-format",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--roboflow-key", default=None, help="Roboflow API key (or ROBOFLOW_API_KEY)")
    parser.add_argument("--out", default=str(OUT), help="Destination folder (default: external_data/)")
    parser.add_argument("--skip-roboflow", action="store_true", help="Skip the Roboflow tray dataset")
    parser.add_argument("--skip-kaggle", action="store_true", help="Skip the Kaggle datasets")
    return parser.parse_args()


def download_roboflow(api_key, out):
    """Download the Food Tray Detection dataset in YOLOv8 format."""
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(RF_WORKSPACE).project(RF_PROJECT)
    versions = project.versions()  # newest first
    print(f"  Roboflow '{RF_PROJECT}' has {len(versions)} versions; using the latest.")
    version = versions[0]
    dest = out / RF_PROJECT
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading '{RF_WORKSPACE}/{RF_PROJECT}' version {getattr(version, 'version', '?')} ({RF_FORMAT}) -> {dest}")
    version.download(RF_FORMAT, location=str(dest), overwrite=True)
    print(f"  Done: {dest}")


def download_kaggle(name, ref, out):
    """Download a Kaggle dataset zip and unzip it."""
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading kaggle:{ref} -> {dest}")
    env = os.environ.copy()
    cmd = [
        sys.executable, "-m", "kaggle",
        "datasets", "download", "-d", ref,
        "-p", str(dest), "--unzip", "--quiet",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"  Kaggle download failed for {ref}:\n{proc.stderr}")
    print(f"  Done: {dest}")


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_roboflow:
        api_key = args.roboflow_key or os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            print("[skip] Roboflow: no API key (set ROBOFLOW_API_KEY or --roboflow-key)")
        else:
            download_roboflow(api_key, out)

    if not args.skip_kaggle:
        has_kaggle_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        has_kaggle_json = (Path.home() / ".kaggle" / "kaggle.json").exists()
        if not (has_kaggle_env or has_kaggle_json):
            print("[skip] Kaggle: no credentials (set KAGGLE_USERNAME/KAGGLE_KEY or place ~/.kaggle/kaggle.json)")
        else:
            for name, ref in KAGGLE_DATASETS.items():
                download_kaggle(name, ref, out)

    print(f"\nAll done. Datasets are in {out} — review them, then upload to Roboflow "
          f"(see scripts/setup_roboflow.py) to annotate the interaction classes.")


if __name__ == "__main__":
    main()
