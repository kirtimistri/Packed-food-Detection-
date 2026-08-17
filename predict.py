import argparse
import json
from pathlib import Path

from ultralytics import YOLO

# Class names - order MUST match data/dataset.yaml
HAND_FOOD_CLASS = "hand_holding_packed_food"  # ONE box: hand + packed food together
TRAY_HAND_CLASS = "hand_holding_food_tray"    # ONE box: hand + tray together (filled or not)
ITEM_CLASS = "packed_food"                    # each individual packed food item


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect hands holding packed food / food trays in images, video, or webcam"
    )
    parser.add_argument(
        "--weights",
        default="runs/detect/tray_food_detector/weights/best.pt",
        help="Trained model weights",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Image, video file, folder, or 0 for webcam",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Display results in a window")
    parser.add_argument("--save", action="store_true", help="Save annotated images/video")
    parser.add_argument("--json", help="Write detections + interactions to this JSON file")
    return parser.parse_args()


def _box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def is_on_tray(item_box, tray_box):
    """True if a packed_food item sits on a tray.

    An item counts as on the tray when its center is inside the tray box, or
    when at least half of its area overlaps the tray box.
    """
    ix, iy = _box_center(item_box)
    tx1, ty1, tx2, ty2 = tray_box
    if tx1 <= ix <= tx2 and ty1 <= iy <= ty2:
        return True

    ox1, oy1 = max(item_box[0], tx1), max(item_box[1], ty1)
    ox2, oy2 = min(item_box[2], tx2), min(item_box[3], ty2)
    if ox2 <= ox1 or oy2 <= oy1:
        return False
    inter = (ox2 - ox1) * (oy2 - oy1)
    item_area = (item_box[2] - item_box[0]) * (item_box[3] - item_box[1])
    return item_area > 0 and inter / item_area >= 0.5


def _boxes_by_class(result, class_names):
    """Group all boxes of one prediction result by class name."""
    by_name = {}
    for box in result.boxes:
        name = class_names[int(box.cls)]
        by_name.setdefault(name, []).append([round(float(v), 2) for v in box.xyxy[0].tolist()])
    return by_name


def compute_interactions(result, class_names):
    """Derive the interactions from one prediction result.

    Returns a dict with:
      - hand_holding_packed_food: [bbox, ...]  each box is one "hand holding packed food"
      - trays:                    [bbox, ...]  every held tray (filled or not)
      - filled_trays:             [{"tray_bbox", "item_count", "items"}, ...]
                                  held trays that contain packed_food items.
                                  item_count > 0 means "tray filled with packed food
                                  held in hand"; item_count tells how many items.
    """
    by_name = _boxes_by_class(result, class_names)

    hand_food = by_name.get(HAND_FOOD_CLASS, [])
    trays = by_name.get(TRAY_HAND_CLASS, [])
    items = by_name.get(ITEM_CLASS, [])

    filled_trays = []
    for tray in trays:
        on_tray = [item for item in items if is_on_tray(item, tray)]
        filled_trays.append({
            "tray_bbox": tray,
            "item_count": len(on_tray),
            "items": on_tray,
        })

    return {
        "hand_holding_packed_food": hand_food,
        "trays": trays,
        "filled_trays": filled_trays,
    }


def format_summary(filename, interactions):
    """Human-readable one-line summary for an image/frame."""
    parts = []
    if interactions["hand_holding_packed_food"]:
        parts.append(f"{len(interactions['hand_holding_packed_food'])} hand(s) holding packed food")
    for t in interactions["filled_trays"]:
        if t["item_count"] > 0:
            parts.append(f"tray held in hand filled with {t['item_count']} packed item(s)")
    if not parts:
        parts.append("no interactions")
    return f"{filename}: {', '.join(parts)}"


def main():
    args = parse_args()
    model = YOLO(args.weights)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        show=args.show,
        save=args.save,
        # Absolute path so outputs stay in THIS project's runs/ folder
        # (the global ultralytics setting may point runs_dir elsewhere).
        project=str(Path(__file__).resolve().parent / "runs" / "predict"),
        name="inference",
    )

    per_image = []
    for result in results:
        class_names = result.names
        interactions = compute_interactions(result, class_names)
        print(format_summary(Path(result.path).name, interactions))

        per_image.append({
            "file": Path(result.path).name,
            "detections": [
                {
                    "class": class_names[int(box.cls)],
                    "confidence": round(float(box.conf), 4),
                    "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                }
                for box in result.boxes
            ],
            "interactions": interactions,
        })

    if args.json:
        Path(args.json).write_text(json.dumps(per_image, indent=2), encoding="utf-8")
        print(f"Wrote results for {len(per_image)} image(s) to {args.json}")


if __name__ == "__main__":
    main()
