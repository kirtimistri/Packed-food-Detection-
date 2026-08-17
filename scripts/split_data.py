import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split raw labeled images (images/ + labels/ folders) into YOLO train/val/test"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Folder containing images/ and labels/ subfolders",
    )
    parser.add_argument("--dest", default="data", help="Output dataset folder")
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    source = Path(args.source)
    src_images = source / "images"
    src_labels = source / "labels"
    if not src_images.is_dir() or not src_labels.is_dir():
        raise SystemExit("--source must contain images/ and labels/ folders")

    images = sorted(p for p in src_images.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    images = [p for p in images if (src_labels / f"{p.stem}.txt").exists()]
    print(f"Found {len(images)} images with matching labels")

    random.shuffle(images)
    n_test = int(len(images) * (1.0 - args.train - args.val))
    n_val = int(len(images) * args.val)
    splits = {
        "test": images[:n_test],
        "val": images[n_test:n_test + n_val],
        "train": images[n_test + n_val:],
    }

    dest = Path(args.dest)
    for split, files in splits.items():
        if not files:
            print(f"[WARN] No images for split: {split}")
            continue
        img_dir = dest / "images" / split
        lbl_dir = dest / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(src_labels / f"{img.stem}.txt", lbl_dir / f"{img.stem}.txt")
        print(f"{split}: {len(files)} images -> {img_dir}")

    print("Done. Next: python scripts/verify_dataset.py --root data --nc 3")


if __name__ == "__main__":
    main()
