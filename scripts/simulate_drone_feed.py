#!/usr/bin/env python3
"""
Drone Camera Feed Simulator for ROS2

Publishes synthetic drone footage to a ROS2 image topic so the detection
and tracking nodes can be tested without a real drone or camera.

Two modes:
  1. --source <video_file>  : streams a local video as if from a drone camera
  2. --source webcam        : uses the default webcam

Publishes to:
  /drone/camera/image_raw  (sensor_msgs/Image)
  /drone/camera/camera_info  (sensor_msgs/CameraInfo)

Usage:
  python scripts/simulate_drone_feed.py --source path/to/drone_footage.mp4
  python scripts/simulate_drone_feed.py --source webcam --fps 30
  ros2 run drone_tracker simulate_drone_feed --ros-args -p source:=video.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header
from builtin_interfaces.msg import Time


class DroneSimulatorNode(Node):
    """Simulates a drone camera by streaming a video file to ROS2 topics."""

    def __init__(self, source: str, fps: float, loop: bool, scale: float) -> None:
        super().__init__("drone_simulator")
        self._bridge = CvBridge()
        self._loop = loop
        self._target_fps = fps
        self._scale = scale
        self._frame_idx = 0

        if source == "webcam":
            self._cap = cv2.VideoCapture(0)
        else:
            self._cap = cv2.VideoCapture(source)

        if not self._cap.isOpened():
            self.get_logger().fatal(f"Cannot open source: {source}")
            raise RuntimeError(f"Cannot open: {source}")

        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.get_logger().info(
            f"Source: {source} | {w}x{h} @ {src_fps:.1f} fps | "
            f"Total frames: {total if total > 0 else 'N/A'}"
        )

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._image_pub = self.create_publisher(Image, "/drone/camera/image_raw", qos)
        self._info_pub = self.create_publisher(CameraInfo, "/drone/camera/camera_info", qos)

        period = 1.0 / self._target_fps
        self._timer = self.create_timer(period, self._publish_frame)
        self.get_logger().info(f"Publishing at {self._target_fps:.1f} fps")

    def _publish_frame(self) -> None:
        ret, frame = self._cap.read()

        if not ret:
            if self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()
                if not ret:
                    self.get_logger().warn("Loop: failed to read first frame")
                    return
            else:
                self.get_logger().info("End of video — shutting down simulator")
                self._timer.cancel()
                rclpy.shutdown()
                return

        self._frame_idx += 1

        if self._scale != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(
                frame,
                (int(w * self._scale), int(h * self._scale)),
                interpolation=cv2.INTER_LINEAR,
            )

        # Add simulated drone telemetry overlay
        frame = self._add_hud(frame)

        now = self.get_clock().now()
        header = Header()
        header.stamp = now.to_msg()
        header.frame_id = "drone_camera"

        try:
            img_msg = self._bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            img_msg.header = header
            self._image_pub.publish(img_msg)
        except Exception as e:
            self.get_logger().warn(f"Image publish error: {e}")
            return

        h, w = frame.shape[:2]
        info_msg = self._make_camera_info(w, h, header)
        self._info_pub.publish(info_msg)

    def _add_hud(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Simulated telemetry values
        altitude = 50.0 + 5.0 * np.sin(self._frame_idx * 0.02)
        speed = 5.0 + 2.0 * np.cos(self._frame_idx * 0.03)

        lines = [
            f"ALT: {altitude:.1f} m",
            f"SPD: {speed:.1f} m/s",
            f"FRM: {self._frame_idx}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(
                overlay, line, (w - 180, 24 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
            )

        # Crosshair
        cx, cy = w // 2, h // 2
        cv2.line(overlay, (cx - 20, cy), (cx + 20, cy), (0, 255, 0), 1)
        cv2.line(overlay, (cx, cy - 20), (cx, cy + 20), (0, 255, 0), 1)
        cv2.circle(overlay, (cx, cy), 30, (0, 255, 0), 1)

        return cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

    @staticmethod
    def _make_camera_info(width: int, height: int, header: Header) -> CameraInfo:
        info = CameraInfo()
        info.header = header
        info.width = width
        info.height = height
        info.distortion_model = "plumb_bob"
        # Approximate intrinsics for a typical drone camera
        fx = fy = max(width, height) * 0.8
        cx = width / 2.0
        cy = height / 2.0
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def destroy_node(self) -> None:
        if self._cap.isOpened():
            self._cap.release()
        super().destroy_node()


def main(args=None) -> None:
    p = argparse.ArgumentParser(description="Drone camera feed simulator for ROS2")
    p.add_argument("--source", default="webcam", help="Video file path or 'webcam'")
    p.add_argument("--fps", type=float, default=30.0, help="Publish rate (fps)")
    p.add_argument("--loop", action="store_true", default=True, help="Loop video file")
    p.add_argument("--scale", type=float, default=1.0, help="Scale factor for frames")
    cli_args, ros_args = p.parse_known_args()

    rclpy.init(args=ros_args)
    node = DroneSimulatorNode(
        source=cli_args.source,
        fps=cli_args.fps,
        loop=cli_args.loop,
        scale=cli_args.scale,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
