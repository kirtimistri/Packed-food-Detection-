import argparse
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Verify a YOLO dataset before training")
    parser.add_argument("--root", default="data", help="Dataset folder with images/ and labels/")
    parser.add_argument("--nc", type=int, default=3, help="Number of classes")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    problems = 0

    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.is_dir():
            print(f"[INFO] Missing folder (ok if not used): {img_dir}")
            continue

        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        print(f"{split}: {len(images)} images")

        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.is_file():
                print(f"[ERROR] Missing label: {lbl}")
                problems += 1
                continue
            for line in lbl.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    print(f"[ERROR] Bad label line in {lbl}: {line}")
                    problems += 1
                    continue
                try:
                    values = [float(v) for v in parts]
                except ValueError:
                    print(f"[ERROR] Non-numeric label line in {lbl}: {line}")
                    problems += 1
                    continue
                if int(values[0]) >= args.nc:
                    print(f"[ERROR] Class index out of range (0-{args.nc - 1}) in {lbl}: {line}")
                    problems += 1
                if any(v < 0.0 or v > 1.0 for v in values[1:]):
                    print(f"[ERROR] BBox coordinate out of range (0-1) in {lbl}: {line}")
                    problems += 1

    print(f"Problems found: {problems}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
