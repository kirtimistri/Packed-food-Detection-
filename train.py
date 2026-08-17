import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 to detect hands holding packed food / food trays"
    )
    parser.add_argument("--data", default="data/dataset.yaml", help="Path to dataset.yaml")
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Pretrained backbone (yolov8n/s/m/l/x.pt) or a previous run's best.pt to resume",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="0, 0,1, cpu... (default: auto GPU else CPU)")
    parser.add_argument("--name", default="tray_food_detector", help="Output run name")
    parser.add_argument("--export-onnx", action="store_true", help="Export best model to ONNX")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device is None:
        args.device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Device: {args.device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        # Absolute path so outputs stay in THIS project's runs/ folder
        # (the global ultralytics setting may point runs_dir elsewhere).
        project=str(Path(__file__).resolve().parent / "runs"),
        patience=30,
        seed=42,
    )

    metrics = model.val()
    print(f"Validation mAP50-95: {metrics.box.map:.4f} | mAP50: {metrics.box.map50:.4f}")

    best = f"runs/detect/{args.name}/weights/best.pt"
    print(f"Best model: {best}")

    if args.export_onnx:
        model.export(format="onnx")


if __name__ == "__main__":
    main()
