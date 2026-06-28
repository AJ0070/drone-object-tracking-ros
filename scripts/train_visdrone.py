#!/usr/bin/env python3
"""
Fine-tune YOLOv8 on the VisDrone dataset for aerial object detection.

VisDrone is a large-scale benchmark collected by drones covering pedestrians,
vehicles, and cyclists from a top-down perspective — exactly the viewpoint
COCO-trained models struggle with.

Classes (10):
  0: pedestrian   1: people       2: bicycle      3: car
  4: van          5: truck        6: tricycle      7: awning-tricycle
  8: bus          9: motor

Usage:
  python scripts/train_visdrone.py                        # fine-tune yolov8s, 50 epochs
  python scripts/train_visdrone.py --model yolov8m.pt --epochs 100 --device cuda
  python scripts/train_visdrone.py --data /path/to/VisDrone.yaml  # custom dataset path

After training, the best weights will be at:
  runs/detect/visdrone/weights/best.pt

Use them with the demo:
  python scripts/standalone_demo.py --source drone.mp4 --model runs/detect/visdrone/weights/best.pt --sahi
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path


VISDRONE_YAML_TEMPLATE = textwrap.dedent("""
# VisDrone2019 dataset configuration for YOLOv8
# Download: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/VisDrone.yaml

# Ultralytics will auto-download VisDrone when this path is used
path: {dataset_dir}
train: VisDrone2019-DET-train/images
val:   VisDrone2019-DET-val/images
test:  VisDrone2019-DET-test-dev/images

nc: 10
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
""").strip()


def train(args: argparse.Namespace) -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is required: pip install ultralytics")

    # Use built-in VisDrone config (ultralytics auto-downloads dataset)
    data_cfg = args.data or "VisDrone"

    print(f"[INFO] Starting VisDrone fine-tune")
    print(f"       Base model : {args.model}")
    print(f"       Dataset    : {data_cfg}")
    print(f"       Epochs     : {args.epochs}")
    print(f"       Image size : {args.imgsz}")
    print(f"       Device     : {args.device}")
    print(f"       Batch size : {args.batch}")

    model = YOLO(args.model)

    results = model.train(
        data=data_cfg,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name="visdrone",
        # Augmentations tuned for aerial imagery
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,        # rotational augmentation for top-down view
        translate=0.1,
        scale=0.5,
        flipud=0.5,          # vertical flip valid for aerial (unlike ground cameras)
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        # Regularisation
        dropout=0.0,
        weight_decay=0.0005,
        warmup_epochs=3,
        patience=args.patience,
        save=True,
        plots=True,
        verbose=True,
    )

    best_weights = Path("runs/detect/visdrone/weights/best.pt")
    if best_weights.exists():
        print(f"\n[INFO] Training complete. Best weights: {best_weights}")
        print(f"\n[INFO] Run inference with:")
        print(f"       python scripts/standalone_demo.py \\")
        print(f"         --source drone.mp4 \\")
        print(f"         --model {best_weights} \\")
        print(f"         --sahi --conf 0.3")
    else:
        print(f"\n[INFO] Training complete. Check runs/detect/visdrone/ for outputs.")

    return results


def validate(args: argparse.Namespace) -> None:
    """Evaluate a trained model on the VisDrone validation set."""
    from ultralytics import YOLO
    model = YOLO(args.model)
    metrics = model.val(data=args.data or "VisDrone", imgsz=args.imgsz, device=args.device)
    print(f"\nmAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on VisDrone for aerial object detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default="yolov8s.pt",
                   help="Base YOLO weights to fine-tune from")
    p.add_argument("--data", default=None,
                   help="Path to VisDrone YAML (omit to use ultralytics built-in auto-download)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=1280,
                   help="Training image size (1280 recommended for small aerial objects)")
    p.add_argument("--batch", type=int, default=8,
                   help="Batch size (reduce if OOM; -1 = auto)")
    p.add_argument("--device", default="cpu",
                   help="Training device: cpu / cuda / 0,1 (multi-GPU)")
    p.add_argument("--patience", type=int, default=20,
                   help="Early stopping patience (epochs without improvement)")
    p.add_argument("--validate", action="store_true",
                   help="Run validation only (skip training)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.validate:
        validate(args)
    else:
        train(args)
