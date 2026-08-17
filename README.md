# Packed Food & Food Tray Hand-Detection (YOLOv8)

YOLOv8 pipeline that detects interactions in images, video, or webcam (3 classes):

- `hand_holding_packed_food` - a hand holding packed food (ONE box covering hand + packet)
- `hand_holding_food_tray` - a hand holding a food tray (ONE box covering hand + tray)
- `packed_food` - each individual packed food item

The first two classes are labeled as **ONE bounding box** covering the hand + object together (the whole interaction). The `packed_food` class is labeled per item so `predict.py` can count how many items sit on a held tray (`filled_trays` in the JSON output).

## Project structure

```
food tray detection/
├── data/
│   ├── dataset.yaml          # class config + train/val/test paths
│   ├── images/train|val|test # images, one per label (created by split_data.py)
│   └── labels/train|val|test # YOLO .txt labels (class cx cy w h, normalized 0-1)
├── scripts/
│   ├── split_data.py         # split raw images+labels into train/val/test
│   └── verify_dataset.py     # check labels/bboxes before training
├── train.py                  # train YOLOv8 on your dataset
├── predict.py                # run detection on images/video/webcam
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Step 1 - Collect & label data

You need 3 classes. A box belongs to `hand_holding_packed_food` when a hand is grabbing/holding a packet, and to `hand_holding_food_tray` when a hand is carrying a food tray (with or without food on it). Additionally, label **every individual packed food item** as `packed_food` (including items on a held tray) - these enable the tray-fill counting in `predict.py`. Aim for 200+ images per class (mix of store, canteen, cafeteria scenes).

Recommended: use [Roboflow](https://app.roboflow.com) to annotate, then export in **YOLOv8 format** (Roboflow gives you train/valid/test split automatically). Download and unzip it into a temp folder, then point its `data.yaml` at the project, or:

1. Unzip the Roboflow export and copy the `train`, `valid`, `test` folders so that
   `data/images/train|val|test` and `data/labels/train|val|test` are populated.
2. The class order in `data/dataset.yaml` MUST match Roboflow's class order.

If you collect your own images + labels (e.g. with [labelImg](https://github.com/HumanSignal/labelImg) in YOLO format), use:

```bash
python scripts/split_data.py --source path/to/raw_folder --dest data
```

## Step 2 - Verify the dataset

```bash
python scripts/verify_dataset.py --root data --nc 3
```

Fixes any errors (missing labels, class indexes out of range, bbox coords outside 0-1) **before** training.

## Step 3 - Train

```bash
python train.py --epochs 100 --imgsz 640 --batch 16
```

- Auto-picks GPU if available, else CPU.
- Start from a bigger backbone for more accuracy: `--weights yolov8s.pt` / `yolov8m.pt`.
- Output: `runs/detect/tray_food_detector/weights/best.pt`
- Add `--export-onnx` to also export an ONNX model.

## Step 4 - Infer

```bash
python predict.py --source data/images/val --save          # folder
python predict.py --source video.mp4 --save                # video
python predict.py --source 0 --show                        # webcam
python predict.py --source image.jpg --json results.json   # detections + interactions as JSON

The `--json` output now includes an `interactions` block per image:

- `hand_holding_packed_food` - bounding boxes of the detected hand+packet interactions
- `trays` - every held tray
- `filled_trays` - held trays that contain `packed_food` items, each with `item_count`

An `item_count > 0` on a tray means **"tray filled with packed food held in hand"**, and `item_count` tells you how many items are on it.
```

Results (annotated images/video + optional JSON) go to `runs/predict/inference/`.

## Collect frames from the CCTV cameras

Both cameras are preconfigured in `collect_frames.py`:

```bash
python collect_frames.py --test                    # just check both streams connect
python collect_frames.py                           # capture ~10 min per camera (defaults)
```

- Saves only frames with motion (default moved-area ratio > 1%) to `data_collection/cam_11554/` and `data_collection/cam_13554/`.
- Defaults: every 2s max, up to 2000 frames per camera, 10 minutes per camera.
- Common tweaks: `--min-secs 1800` (30 min), `--interval 1`, `--max-save 5000`, `--motion-threshold 0` (save all frames).

**Roboflow annotation workflow:** upload the captured frames to a Roboflow project and label every frame that shows a hand holding packed food (`hand_holding_packed_food`) or a hand holding a food tray (`hand_holding_food_tray`). Export in **YOLOv8** format, then feed the zip to the Colab notebook (`train_on_colab.ipynb`).

## Train on Google Colab (recommended for no local GPU)

No setup needed on your PC - everything runs in the cloud.

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. **File > Upload notebook** -> select `train_on_colab.ipynb` from this folder
3. **Runtime > Change runtime type** -> GPU
4. Run the cells in order:
   - Cell 1: installs Ultralytics + checks GPU
   - Cell 2: provide your dataset (type `1` to upload a Roboflow YOLOv8 zip, or `2` for a Google Drive folder)
   - Cell 3: normalizes the dataset layout + writes `dataset.yaml`
   - Cell 4: verifies labels
   - Cell 5: trains (edit epochs/imgsz/batch/model size there)
   - Cell 6: downloads the results zip (contains `weights/best.pt`)

## Tips

- The model only recognizes the classes it was trained on. Item counting on trays is built in: label every item as `packed_food` and `predict.py` reports `item_count` per held tray. If an item is small or heavily occluded, raising `--conf` reduces false counts.
- Small datasets overfit fast - start with `yolov8n.pt` and raise `--epochs`, or use Roboflow's augmentation when exporting.
