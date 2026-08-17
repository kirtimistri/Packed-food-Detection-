"""Capture frames from CCTV RTSP cameras for a Roboflow annotation dataset.

Saves a frame only when the scene changed enough since the last save
(motion-gated) to avoid hundreds of near-identical frames.

Usage:
    python collect_frames.py --test              # check cameras are reachable
    python collect_frames.py                     # capture with defaults
    python collect_frames.py --min-secs 3600     # run for an hour
    python collect_frames.py --out snapshots --interval 3.0 --motion-threshold 0.005
"""

import argparse
import os
import re
import time
from pathlib import Path

import cv2

# These cameras stream H.265/HEVC; over UDP the parameter packets get lost and
# the decoder fails ("VPS 0 does not exist"). TCP transport fixes it. Must be
# set before any VideoCapture is created.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

DEFAULT_CAMS = [
    "rtsp://admin:admin%40123@122.176.136.141:11554/media/video1",
    "rtsp://admin:admin%40123@122.176.136.141:13554/media/video1",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture frames from CCTV RTSP cameras for a Roboflow annotation dataset"
    )
    parser.add_argument("--cams", nargs="+", default=DEFAULT_CAMS, help="One or more RTSP URLs")
    parser.add_argument("--out", default="snapshots", help="Output folder (one subfolder per camera)")
    parser.add_argument("--interval", type=float, default=2.0, help="Min seconds between saved frames")
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.01,
        help="Save only if the moved area ratio exceeds this (0 = save every interval)",
    )
    parser.add_argument("--min-secs", type=int, default=1800, help="Capture for this many seconds per camera")
    parser.add_argument("--max-save", type=int, default=3000, help="Stop a camera after saving this many frames")
    parser.add_argument("--test", action="store_true", help="Test connections and exit")
    return parser.parse_args()


def folder_name(url):
    match = re.search(r":(\d+)/", url)
    return f"cam_{match.group(1)}" if match else "cam_unknown"


def capture_loop(url, out_dir, interval, motion_threshold, min_secs, max_save, test):
    out_dir.mkdir(parents=True, exist_ok=True)
    bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=30, detectShadows=False)

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print(f"[cam {url}] FAILED to open - check network/VPN and credentials")
        return
    print(f"[cam {url}] connected")
    if test:
        # The first read often fails while the decoder syncs on a keyframe.
        for _ in range(5):
            ret, _ = cap.read()
            if ret:
                break
            time.sleep(0.5)
        cap.release()
        print(f"[cam {url}] read OK" if ret else f"[cam {url}] connected but read failed")
        return

    start = time.time()
    last_save = 0.0
    saved = 0
    consecutive_failures = 0
    while time.time() - start < min_secs and saved < max_save:
        ret, frame = cap.read()
        if not ret:
            consecutive_failures += 1
            if consecutive_failures >= 10:  # stream dropped: reconnect
                print(f"[cam {url}] stream dropped, reconnecting...")
                cap.release()
                time.sleep(5)
                cap = cv2.VideoCapture(url)
                if not cap.isOpened():
                    print(f"[cam {url}] reconnect failed, waiting 15s")
                    time.sleep(15)
                    cap = cv2.VideoCapture(url)
                consecutive_failures = 0
            else:
                time.sleep(2)
            continue
        consecutive_failures = 0

        now = time.time()
        if now - last_save < interval:
            continue

        if motion_threshold > 0:
            fg = bg.apply(frame)
            ratio = cv2.countNonZero(fg) / fg.size
            if ratio < motion_threshold:
                continue  # scene barely changed

        base = time.strftime("%Y%m%d_%H%M%S")
        fname = out_dir / f"{base}.jpg"
        if fname.exists():  # avoid overwriting within the same second
            fname = out_dir / f"{base}_{saved:05d}.jpg"
        cv2.imwrite(str(fname), frame)
        last_save = now
        saved += 1

    cap.release()
    print(f"[cam {url}] done: {saved} frames -> {out_dir}")


def main():
    args = parse_args()
    for url in args.cams:
        out_dir = Path(args.out) / folder_name(url)
        capture_loop(url, out_dir, args.interval, args.motion_threshold, args.min_secs, args.max_save, args.test)


if __name__ == "__main__":
    main()
