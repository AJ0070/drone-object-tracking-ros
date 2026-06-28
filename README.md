# Drone Object Detection and Tracking with ROS2

Real-time aerial object detection and multi-object tracking pipeline built with **YOLOv8**, **ROS2**, and **OpenCV**. Designed for drone vision systems, publishing structured detections through ROS2 topics for downstream robotics integration.

---

## Architecture

```
/drone/camera/image_raw  (sensor_msgs/Image)
        │
        ▼
┌───────────────────┐
│  detection_node   │  ← YOLOv8 inference
│  (YOLO + OpenCV)  │
└───────────────────┘
        │  /drone/detections  (vision_msgs/Detection2DArray)
        ▼
┌───────────────────┐
│  tracking_node    │  ← Kalman filter + IoU Hungarian matching
│  (SORT-style)     │
└───────────────────┘
        │  /drone/tracked_objects  (vision_msgs/Detection2DArray + track IDs)
        ▼
┌───────────────────┐
│visualization_node │  ← BBox overlay + trajectory drawing
│  (OpenCV)         │
└───────────────────┘
        │  /drone/visualization/image  (sensor_msgs/Image)
```

---

## Key Components

| File | Description |
|------|-------------|
| `drone_tracker/core/yolo_detector.py` | YOLOv8 wrapper — loads model, runs inference, returns typed `Detection` objects |
| `drone_tracker/core/multi_object_tracker.py` | SORT-style tracker: Kalman prediction + IoU matching via Hungarian algorithm |
| `drone_tracker/nodes/detection_node.py` | ROS2 node — bridges camera images to YOLO and publishes `Detection2DArray` |
| `drone_tracker/nodes/tracking_node.py` | ROS2 node — assigns persistent track IDs across frames |
| `drone_tracker/nodes/visualization_node.py` | ROS2 node — annotates frames with boxes, IDs, and trajectories |
| `scripts/standalone_demo.py` | Full pipeline demo **without ROS2** — webcam or video file |
| `scripts/simulate_drone_feed.py` | Publishes a local video as a drone camera feed to ROS2 topics |

---

## Quick Start

### Setup — Virtual Environment

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### Option A — Standalone (no ROS2 needed)

```bash
python scripts/standalone_demo.py                         # webcam
python scripts/standalone_demo.py --source drone.mp4     # video file
python scripts/standalone_demo.py --source drone.mp4 --model yolov8s.pt --device cuda
```

**Controls:** `q` quit · `r` reset tracker

---

## Improving Accuracy on Aerial Footage

COCO-trained models run at 640px struggle with the top-down perspective and small objects typical of drone footage. Three complementary fixes:

### 1 — Lower confidence + higher input resolution (zero-code, run now)

```bash
python scripts/standalone_demo.py --source drone.mp4 \
  --conf 0.3 --imgsz 1280
```

These are now the defaults. `--conf 0.3` catches more small objects; `--imgsz 1280` preserves detail from 4K sources before YOLO downsamples.

### 2 — SAHI tiled inference (biggest win for small/distant objects)

SAHI slices each frame into overlapping tiles (e.g. 8 × 640 px tiles from a 4K frame), runs YOLO on each tile independently, then merges all detections with NMS. Objects too small to detect at full-frame scale become detectable at tile scale.

```bash
python scripts/standalone_demo.py --source drone.mp4 \
  --sahi --slice-size 640 --overlap 0.2 --conf 0.3
```

> Trade-off: ~4–8× slower than single-pass inference. Recommended when accuracy matters more than speed.

### 3 — Fine-tune on VisDrone (best accuracy for drone footage)

VisDrone is a large-scale aerial benchmark with 10 drone-specific classes (pedestrian, car, bus, bicycle …). Fine-tuning on it corrects the perspective mismatch of COCO-trained models.

```bash
# Fine-tune yolov8s for 50 epochs (ultralytics auto-downloads VisDrone)
python scripts/train_visdrone.py --model yolov8s.pt --epochs 50 --device cuda

# Use the fine-tuned weights
python scripts/standalone_demo.py --source drone.mp4 \
  --model runs/detect/visdrone/weights/best.pt --sahi --conf 0.3
```

Combine all three for maximum accuracy:

```bash
python scripts/standalone_demo.py --source drone.mp4 \
  --model runs/detect/visdrone/weights/best.pt \
  --sahi --slice-size 640 --overlap 0.2 \
  --conf 0.25 --imgsz 1280
```

### Option B — Full ROS2 Pipeline

**Prerequisites:** ROS2 Humble/Iron + `vision_msgs` + `cv_bridge`

```bash
# Build
cd <your_ros2_workspace>
colcon build --packages-select drone_tracker
source install/setup.bash

# Launch all three nodes
ros2 launch drone_tracker drone_tracking.launch.py

# Or with custom parameters
ros2 launch drone_tracker drone_tracking.launch.py \
  model_path:=yolov8s.pt \
  device:=cuda \
  confidence_threshold:=0.4 \
  image_topic:=/camera/image_raw
```

**Simulate a drone feed (separate terminal):**

```bash
python scripts/simulate_drone_feed.py --source drone_footage.mp4
```

**Monitor output:**

```bash
ros2 topic echo /drone/detections
ros2 topic hz /drone/tracked_objects
ros2 run rqt_image_view rqt_image_view /drone/visualization/image
```

---

## ROS2 Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/drone/camera/image_raw` | `sensor_msgs/Image` | Input camera feed |
| `/drone/detections` | `vision_msgs/Detection2DArray` | Raw YOLO detections (every frame) |
| `/drone/detections/image` | `sensor_msgs/Image` | Debug: detections overlaid on frame |
| `/drone/detections/count` | `std_msgs/Int32` | Number of detections per frame |
| `/drone/tracked_objects` | `vision_msgs/Detection2DArray` | Tracked objects with persistent IDs |
| `/drone/tracked_objects/count` | `std_msgs/Int32` | Number of active tracks |
| `/drone/visualization/image` | `sensor_msgs/Image` | Annotated output with tracks + trajectories |

Track IDs are encoded in the `Detection2D.id` field as `"track_id:class_name:class_id"`.

---

## Configuration (`config/params.yaml`)

```yaml
model_path: "yolov8n.pt"        # n/s/m/l/x or custom weights
confidence_threshold: 0.5
device: "cpu"                    # cpu / cuda / 0
target_classes: [-1]             # -1 = all; [0, 2] = person + car (COCO IDs)
iou_threshold: 0.3               # tracker association threshold
max_misses: 5                    # frames before track deletion
min_hits_to_confirm: 2           # frames before track becomes visible
```

---

## Tracker Design

The multi-object tracker (`MultiObjectTracker`) implements a SORT-inspired pipeline:

1. **Predict** — each existing track is propagated forward using a Kalman filter (state: `[cx, cy, w, h, vx, vy, vw, vh]`)
2. **Match** — new detections are associated to existing tracks by maximising IoU using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`)
3. **Update** — matched tracks are corrected via the Kalman measurement update; unmatched tracks accumulate misses
4. **Lifecycle** — new tracks spawn for unmatched detections; tracks are deleted after `max_misses` consecutive missed frames; tracks appear in output after `min_hits_to_confirm` hits

---

## Requirements

```
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
scipy>=1.10.0
```

ROS2 dependencies (via `rosdep`): `rclpy`, `sensor_msgs`, `vision_msgs`, `cv_bridge`

---

## License

MIT
