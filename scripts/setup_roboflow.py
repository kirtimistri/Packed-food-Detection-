"""Create a Roboflow project and bulk-upload images for labeling.

Requirements:
  - A Roboflow account + API key: app.roboflow.com -> Settings -> API Keys (free)
  - Provide the key via ROBOFLOW_API_KEY env var or --api-key.

What it does:
  1. Creates (or reuses) an object-detection project in your workspace.
  2. Uploads your CCTV snapshots (snapshots/) and the web-collected images
     (data_collection/) as UNLABELED images, tagged by source via metadata.
  3. Optionally forks the public pre-annotated "Food Tray Detection" dataset
     (baperang/food-tray-detection-9oowq) into your workspace so you can
     merge or reuse its tray annotations (--fork-tray).

Usage:
    export ROBOFLOW_API_KEY=xxxx
    python scripts/setup_roboflow.py
    python scripts/setup_roboflow.py --workspace my-workspace --name food-tray-detection
    python scripts/setup_roboflow.py --fork-tray
    python scripts/setup_roboflow.py --skip-snapshots

NOTE: on the Roboflow free plan, projects are PUBLIC (anyone can view your
images). Use a paid plan if your CCTV frames must stay private.
"""

import argparse
import os
from pathlib import Path

from roboflow import Roboflow

PROJECT_TYPE = "object-detection"
DEFAULT_PROJECT_NAME = "food-tray-detection"
TRAY_UNIVERSE_URL = "https://universe.roboflow.com/baperang/food-tray-detection-9oowq"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# label -> folder to upload (used as batch name + metadata)
UPLOAD_SOURCES = {
    "cctv_snapshots": "snapshots",
    "web_packed_food": "data_collection/hand_holding_packed_food",
    "web_food_tray": "data_collection/hand_holding_food_tray",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api-key", default=None, help="Roboflow API key (or set ROBOFLOW_API_KEY)")
    parser.add_argument("--workspace", default=None, help="Roboflow workspace URL slug")
    parser.add_argument("--name", default=DEFAULT_PROJECT_NAME, help="Project name")
    parser.add_argument(
        "--license",
        default="MIT",
        help="Project license (free plan forces public projects)",
    )
    parser.add_argument("--annotation", default="", help="Annotation format for project creation")
    parser.add_argument("--split", default="train", help="Split for uploaded images (train/valid/test)")
    parser.add_argument("--skip-snapshots", action="store_true", help="Skip the CCTV snapshot upload")
    parser.add_argument("--fork-tray", action="store_true", help="Fork the public pre-annotated tray dataset")
    return parser.parse_args()


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def main():
    args = parse_args()
    api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit(
            "No API key. Create one at app.roboflow.com (Settings > API Keys), "
            "then set ROBOFLOW_API_KEY or pass --api-key."
        )

    rf = Roboflow(api_key=api_key)

    # Workspace: explicit slug, or the account's default workspace.
    ws = rf.workspace(args.workspace)  # None = default workspace for this account
    print(f"Workspace: {ws.url}")

    # Create project (or reuse if it already exists).
    try:
        project = ws.create_project(args.name, PROJECT_TYPE, args.license, args.annotation)
        print(f"Project created: https://app.roboflow.com/{ws.url}/{project.id}")
    except Exception as exc:
        if "already exists" in str(exc).lower():
            project = ws.project(args.name)
            print(f"Project already exists, reusing: https://app.roboflow.com/{ws.url}/{project.id}")
        else:
            raise SystemExit(f"Could not create project: {exc}")

    # Upload images (unlabeled).
    total_uploaded = 0
    for label, folder in UPLOAD_SOURCES.items():
        if args.skip_snapshots and label == "cctv_snapshots":
            continue
        images = list_images(folder)
        if not images:
            print(f"  [{label}] no images found in {folder}")
            continue
        for i, img in enumerate(images, 1):
            try:
                project.upload(
                    str(img),
                    split=args.split,
                    batch_name=label,
                    metadata={"source": label},
                )
                total_uploaded += 1
                if i % 25 == 0 or i == len(images):
                    print(f"  [{label}] {i}/{len(images)}")
            except Exception as exc:
                print(f"  [{label}] FAILED {img.name}: {exc}")
        print(f"  [{label}] done: {len(images)} images")

    # Optionally fork the pre-annotated tray dataset.
    if args.fork_tray:
        print(f"Forking public tray dataset: {TRAY_UNIVERSE_URL}")
        task = ws.fork_project(url=TRAY_UNIVERSE_URL)
        print(f"Fork task started: {task}")

    print(f"\nUploaded {total_uploaded} images total.")
    print("Next steps:")
    print("  1. Open the project, add the 3 classes (0: hand_holding_packed_food, "
          "1: hand_holding_food_tray, 2: packed_food).")
    print("  2. Label the images (Roboflow Smart/assisted labeling helps for repeated objects).")
    print("  3. If you forked the tray dataset, merge it: Project -> Dataset -> Merge.")
    print("  4. Generate a version and export in YOLOv8 format into data/.")


if __name__ == "__main__":
    main()
