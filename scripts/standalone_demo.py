#!/usr/bin/env python3
"""
Standalone drone object detection and tracking demo.

Runs the full YOLO + multi-object tracker pipeline on a video file or
webcam WITHOUT requiring a ROS2 installation. Displays an annotated
window in real time and optionally saves the output.

Usage:
  python scripts/standalone_demo.py                        # webcam
  python scripts/standalone_demo.py --source path/to/video.mp4
  python scripts/standalone_demo.py --source 0 --model yolov8s.pt --device cuda
  python scripts/standalone_demo.py --source video.mp4 --save output.mp4
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drone_tracker.core.yolo_detector import YOLODetector, Detection
from drone_tracker.core.multi_object_tracker import MultiObjectTracker, TrackedObject


# Colour palette for distinct track IDs
_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def _color(track_id: int) -> Tuple[int, int, int]:
    return _PALETTE[track_id % len(_PALETTE)]


def _draw_tracked(
    frame: np.ndarray,
    tracked: List[TrackedObject],
    trajectories: Dict[int, collections.deque],
    show_traj: bool,
    fps: float,
) -> np.ndarray:
    h, w = frame.shape[:2]

    for obj in tracked:
        color = _color(obj.track_id)
        x1, y1, x2, y2 = int(obj.x1), int(obj.y1), int(obj.x2), int(obj.y2)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Trajectory
        if show_traj and obj.track_id in trajectories:
            pts = list(trajectories[obj.track_id])
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                c = tuple(int(v * alpha) for v in color)
                cv2.line(frame, pts[i - 1], pts[i], c, 1, cv2.LINE_AA)

        # Label
        label = f"#{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )

    # HUD
    hud_lines = [
        f"Tracks: {len(tracked)}",
        f"FPS: {fps:.1f}",
    ]
    for i, line in enumerate(hud_lines):
        cv2.putText(
            frame, line, (10, 28 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA,
        )

    return frame


def run(args: argparse.Namespace) -> None:
    print(f"[INFO] Loading YOLO model: {args.model} on {args.device}")
    detector = YOLODetector(
        model_path=args.model,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        imgsz=args.imgsz,
    )

    tracker = MultiObjectTracker(
        iou_threshold=args.track_iou,
        max_misses=args.max_misses,
        min_hits_to_confirm=args.min_hits,
        class_aware=not args.no_class_aware,
    )

    trajectories: Dict[int, collections.deque] = {}

    # Open video source
    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[INFO] Source: {args.source} | {frame_w}x{frame_h} @ {src_fps:.1f} fps")

    # Optional video writer
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, src_fps, (frame_w, frame_h))
        print(f"[INFO] Saving output to: {args.save}")

    # Warmup
    if args.warmup:
        print("[INFO] Warming up model...")
        detector.warmup()

    frame_idx = 0
    fps_deque: collections.deque = collections.deque(maxlen=30)
    t_prev = time.perf_counter()

    print("[INFO] Running — press 'q' to quit, 'r' to reset tracker")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream")
            break

        frame_idx += 1

        # Detection
        result = detector.detect_tiled(frame, slice_size=args.slice_size, overlap_ratio=args.overlap) \
            if args.sahi else detector.detect(frame)

        # Tracking
        tracked = tracker.update(result.detections)

        # Update trajectories
        active_ids = set()
        for obj in tracked:
            active_ids.add(obj.track_id)
            if obj.track_id not in trajectories:
                trajectories[obj.track_id] = collections.deque(maxlen=args.traj_len)
            cx, cy = obj.center
            trajectories[obj.track_id].append((int(cx), int(cy)))

        for tid in list(trajectories):
            if tid not in active_ids:
                del trajectories[tid]

        # FPS
        t_now = time.perf_counter()
        fps_deque.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        fps = sum(fps_deque) / len(fps_deque)

        # Draw
        annotated = _draw_tracked(frame.copy(), tracked, trajectories, args.show_traj, fps)

        if args.show_detections:
            for det in result.detections:
                cv2.rectangle(
                    annotated,
                    (int(det.x1), int(det.y1)),
                    (int(det.x2), int(det.y2)),
                    (0, 255, 0), 1,
                )

        if writer:
            writer.write(annotated)

        if not args.no_display:
            cv2.imshow("Drone Object Tracking", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[INFO] Quit by user")
                break
            elif key == ord("r"):
                tracker.reset()
                trajectories.clear()
                print("[INFO] Tracker reset")

        if frame_idx % 30 == 0:
            mode = "SAHI" if result.tiled else "standard"
            print(
                f"[INFO] Frame {frame_idx} | "
                f"Detections: {len(result.detections)} | "
                f"Tracks: {len(tracked)} | "
                f"FPS: {fps:.1f} | "
                f"Inference: {result.inference_ms:.1f} ms [{mode}]"
            )

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done — processed {frame_idx} frames")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone drone object detection and tracking demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Source / model
    p.add_argument("--source", default="0", help="Video file path or camera index")
    p.add_argument("--model", default="yolov8s.pt", help="YOLO weights (e.g. yolov8s.pt, visdrone.pt)")
    p.add_argument("--device", default="cpu", help="Inference device: cpu / cuda / 0")

    # Detection — aerial-optimised defaults
    p.add_argument("--conf", type=float, default=0.3,
                   help="Detection confidence threshold (0.25–0.4 suits aerial footage)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="YOLO inference resolution (1280 retains detail from 4K sources)")

    # SAHI tiled inference
    p.add_argument("--sahi", action="store_true", default=False,
                   help="Enable SAHI sliced inference (much better for small objects). "
                        "Requires: pip install sahi")
    p.add_argument("--slice-size", type=int, default=640,
                   help="Tile size for SAHI (used with --sahi)")
    p.add_argument("--overlap", type=float, default=0.2,
                   help="Tile overlap ratio for SAHI (0.1–0.3 recommended)")

    # Tracking
    p.add_argument("--track-iou", type=float, default=0.3, help="Tracking IoU threshold")
    p.add_argument("--max-misses", type=int, default=5, help="Frames before track deletion")
    p.add_argument("--min-hits", type=int, default=2, help="Min hits to confirm a track")
    p.add_argument("--no-class-aware", action="store_true", help="Disable class-aware matching")

    # Display / output
    p.add_argument("--traj-len", type=int, default=30, help="Trajectory history length")
    p.add_argument("--show-traj", action="store_true", default=True, help="Draw trajectories")
    p.add_argument("--show-detections", action="store_true", help="Also draw raw detections")
    p.add_argument("--no-display", action="store_true", help="Run headless (no GUI window)")
    p.add_argument("--warmup", action="store_true", default=True, help="Warmup model before running")
    p.add_argument("--save", default="", help="Save annotated output to this .mp4 path")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
