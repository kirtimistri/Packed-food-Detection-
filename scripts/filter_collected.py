"""Clean up collected images before annotation.

Moves obviously unusable files out of data_collection/ into
data_collection/_rejected/<reason>/, and prints a per-image summary with the
top COCO detections (yolov8n) so you can spot irrelevant images by eye.

Auto-rejected: corrupt/unreadable, too small, blank (near-uniform), duplicates.

Usage:
    python scripts/filter_collected.py                 # full run with detector summary
    python scripts/filter_collected.py --no-detector   # skip the slow COCO pass
"""

import argparse
import hashlib
from pathlib import Path

import cv2
from ultralytics import YOLO

MIN_DIM = 300          # minimum width AND height in pixels
BLANK_STD = 8.0        # grayscale std below this = blank/near-uniform
TOP_N = 3              # how many top detections to show per image


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="data_collection", help="Collected images folder")
    parser.add_argument(
        "--no-detector", action="store_true", help="Skip the COCO detection summary (faster)"
    )
    return parser.parse_args()


def reject(img_path, reason, rejected_root):
    dest_dir = rejected_root / reason
    dest_dir.mkdir(parents=True, exist_ok=True)
    img_path.rename(dest_dir / img_path.name)
    return reason


def main():
    args = parse_args()
    root = Path(args.root)
    rejected_root = root / "_rejected"
    seen_hashes = {}  # sha1 -> original path

    model = None if args.no_detector else YOLO("yolov8n.pt")

    total = kept = 0
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    if not class_dirs:
        print(f"No class folders found under {root}")
        return

    for class_dir in class_dirs:
        for img_path in sorted(class_dir.iterdir()):
            total += 1

            image = cv2.imread(str(img_path))
            if image is None or image.size == 0:
                reject(img_path, "corrupt", rejected_root)
                continue
            h, w = image.shape[:2]
            if w < MIN_DIM or h < MIN_DIM:
                reject(img_path, "too_small", rejected_root)
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < BLANK_STD:
                reject(img_path, "blank", rejected_root)
                continue

            digest = hashlib.sha1(img_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                reject(img_path, "duplicate", rejected_root)
                continue
            seen_hashes[digest] = img_path

            kept += 1
            label = ""
            if model is not None:
                results = model(image, verbose=False)
                dets = []
                for r in results:
                    for box in r.boxes:
                        dets.append((float(box.conf), r.names[int(box.cls)]))
                dets.sort(reverse=True)
                label = ", ".join(f"{name}({conf:.2f})" for conf, name in dets[:TOP_N]) or "NO COCO DETECTIONS"
            print(f"  KEEP {class_dir.name:28s} {img_path.name:42s} {w}x{h} | {label}")

    print(f"\nTotal: {total} | kept: {kept} | rejected: {total - kept} -> {rejected_root}")
    print("Review the kept images (and _rejected/ if you disagree) before annotating.")


if __name__ == "__main__":
    main()
