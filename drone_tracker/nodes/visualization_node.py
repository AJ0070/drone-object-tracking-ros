"""
ROS2 Visualization Node

Subscribes to the raw camera image and tracked object detections, overlays
bounding boxes with track IDs and trajectories, and publishes an annotated
image for monitoring.

Topics
------
Subscribed:
  /drone/camera/image_raw   (sensor_msgs/Image)
  /drone/tracked_objects    (vision_msgs/Detection2DArray)

Published:
  /drone/visualization/image  (sensor_msgs/Image)
"""

from __future__ import annotations

import collections
from typing import Dict, List, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

# Distinct BGR colours for up to 20 track IDs (cycles beyond 20)
_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def _track_color(track_id: int) -> Tuple[int, int, int]:
    return _PALETTE[track_id % len(_PALETTE)]


class VisualizationNode(Node):
    """Annotates camera frames with tracked bounding boxes and trajectories."""

    def __init__(self) -> None:
        super().__init__("visualization_node")

        self.declare_parameter("show_trajectories", True)
        self.declare_parameter("trajectory_max_len", 30)
        self.declare_parameter("show_confidence", True)
        self.declare_parameter("show_track_id", True)
        self.declare_parameter("font_scale", 0.55)
        self.declare_parameter("line_thickness", 2)

        self._show_traj = self.get_parameter("show_trajectories").value
        self._traj_len = self.get_parameter("trajectory_max_len").value
        self._show_conf = self.get_parameter("show_confidence").value
        self._show_id = self.get_parameter("show_track_id").value
        self._font_scale = self.get_parameter("font_scale").value
        self._thickness = self.get_parameter("line_thickness").value

        self._bridge = CvBridge()

        # Trajectory history keyed by track ID
        self._trajectories: Dict[int, collections.deque] = {}
        self._latest_tracks: List = []

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._image_sub = self.create_subscription(
            Image,
            "/drone/camera/image_raw",
            self._image_callback,
            sensor_qos,
        )
        self._tracked_sub = self.create_subscription(
            Detection2DArray,
            "/drone/tracked_objects",
            self._tracks_callback,
            10,
        )
        self._vis_pub = self.create_publisher(
            Image, "/drone/visualization/image", sensor_qos
        )

        self.get_logger().info("VisualizationNode ready")

    def _tracks_callback(self, msg: Detection2DArray) -> None:
        self._latest_tracks = msg.detections
        for det in msg.detections:
            track_id = self._parse_track_id(det.id)
            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            if track_id not in self._trajectories:
                self._trajectories[track_id] = collections.deque(maxlen=self._traj_len)
            self._trajectories[track_id].append((int(cx), int(cy)))

        # Prune trajectories for tracks no longer active
        active_ids = {self._parse_track_id(d.id) for d in msg.detections}
        stale = [tid for tid in self._trajectories if tid not in active_ids]
        for tid in stale:
            del self._trajectories[tid]

    def _image_callback(self, msg: Image) -> None:
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge failed: {e}")
            return

        annotated = self._annotate(frame)

        try:
            out_msg = self._bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            out_msg.header = msg.header
            self._vis_pub.publish(out_msg)
        except Exception as e:
            self.get_logger().warn(f"Publish failed: {e}")

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]

        for det in self._latest_tracks:
            track_id = self._parse_track_id(det.id)
            color = _track_color(track_id)

            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            bw = det.bbox.size_x
            bh = det.bbox.size_y
            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)

            # Clamp to frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, self._thickness)

            # Trajectory
            if self._show_traj and track_id in self._trajectories:
                pts = list(self._trajectories[track_id])
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    c = tuple(int(v * alpha) for v in color)
                    cv2.line(frame, pts[i - 1], pts[i], c, 1)

            # Label
            parts = []
            if self._show_id:
                parts.append(f"#{track_id}")

            cls_name, _ = self._parse_class(det.id)
            parts.append(cls_name)

            if self._show_conf and det.results:
                conf = det.results[0].hypothesis.score
                parts.append(f"{conf:.2f}")

            label = " ".join(parts)
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self._font_scale, 1
            )
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, self._font_scale, (255, 255, 255), 1,
                cv2.LINE_AA,
            )

        # HUD: active tracks count
        hud = f"Tracks: {len(self._latest_tracks)}"
        cv2.putText(
            frame, hud, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
        )

        return frame

    @staticmethod
    def _parse_track_id(det_id: str) -> int:
        """Extract track ID from id string: 'track_id:class_name:class_id'."""
        try:
            return int(det_id.split(":")[0])
        except (ValueError, IndexError):
            return 0

    @staticmethod
    def _parse_class(det_id: str) -> Tuple[str, int]:
        """Extract (class_name, class_id) from id string."""
        parts = det_id.split(":")
        try:
            if len(parts) >= 3:
                return parts[1], int(parts[2])
            return parts[0], 0
        except (ValueError, IndexError):
            return "unknown", 0


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
