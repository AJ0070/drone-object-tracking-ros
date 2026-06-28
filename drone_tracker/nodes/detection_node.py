"""
ROS2 Detection Node

Subscribes to a drone camera image topic, runs YOLO inference, and publishes
detection results as vision_msgs/Detection2DArray for downstream consumption.

Topics
------
Subscribed:
  /drone/camera/image_raw  (sensor_msgs/Image)

Published:
  /drone/detections        (vision_msgs/Detection2DArray)
  /drone/detections/image  (sensor_msgs/Image) -- annotated debug image
  /drone/detections/count  (std_msgs/Int32)
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from std_msgs.msg import Int32
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    BoundingBox2D,
    ObjectHypothesisWithPose,
)

from drone_tracker.core.yolo_detector import YOLODetector, Detection


class DetectionNode(Node):
    """YOLO-based object detection node for drone camera feeds."""

    def __init__(self) -> None:
        super().__init__("detection_node")

        # Parameters
        self.declare_parameter("model_path", "yolov8n.pt")
        self.declare_parameter("confidence_threshold", 0.5)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("target_classes", [-1])  # -1 means all classes
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("image_topic", "/drone/camera/image_raw")

        model_path = self.get_parameter("model_path").value
        conf_thresh = self.get_parameter("confidence_threshold").value
        iou_thresh = self.get_parameter("iou_threshold").value
        device = self.get_parameter("device").value
        imgsz = self.get_parameter("imgsz").value
        target_classes_param = self.get_parameter("target_classes").value
        self._publish_debug = self.get_parameter("publish_debug_image").value
        image_topic = self.get_parameter("image_topic").value

        target_classes = None if target_classes_param == [-1] else list(target_classes_param)

        # Detector
        self._detector = YOLODetector(
            model_path=model_path,
            confidence_threshold=conf_thresh,
            iou_threshold=iou_thresh,
            device=device,
            target_classes=target_classes,
            imgsz=imgsz,
        )
        self._bridge = CvBridge()

        # QoS for real-time image transport
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers
        self._image_sub = self.create_subscription(
            Image,
            image_topic,
            self._image_callback,
            sensor_qos,
        )

        # Publishers
        self._detection_pub = self.create_publisher(
            Detection2DArray, "/drone/detections", 10
        )
        self._count_pub = self.create_publisher(Int32, "/drone/detections/count", 10)

        if self._publish_debug:
            self._debug_pub = self.create_publisher(
                Image, "/drone/detections/image", sensor_qos
            )

        self.get_logger().info(
            f"DetectionNode ready — model: {model_path}, device: {device}, "
            f"conf: {conf_thresh}, listening on '{image_topic}'"
        )

    def _image_callback(self, msg: Image) -> None:
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge conversion failed: {e}")
            return

        result = self._detector.detect(frame)

        detection_array = self._build_detection_msg(result.detections, msg.header)
        self._detection_pub.publish(detection_array)

        count_msg = Int32()
        count_msg.data = len(result.detections)
        self._count_pub.publish(count_msg)

        if self._publish_debug and hasattr(self, "_debug_pub"):
            debug_frame = self._draw_detections(frame.copy(), result.detections)
            try:
                debug_msg = self._bridge.cv2_to_imgmsg(debug_frame, encoding="bgr8")
                debug_msg.header = msg.header
                self._debug_pub.publish(debug_msg)
            except Exception as e:
                self.get_logger().warn(f"Debug image publish failed: {e}")

        if len(result.detections) > 0:
            self.get_logger().debug(
                f"Detected {len(result.detections)} objects in {result.inference_ms:.1f} ms"
            )

    def _build_detection_msg(
        self, detections: list[Detection], header
    ) -> Detection2DArray:
        array_msg = Detection2DArray()
        array_msg.header = header

        for det in detections:
            d = Detection2D()
            d.header = header

            # Bounding box (center + size format)
            bbox = BoundingBox2D()
            w = det.x2 - det.x1
            h = det.y2 - det.y1
            bbox.center.position.x = det.x1 + w / 2
            bbox.center.position.y = det.y1 + h / 2
            bbox.size_x = w
            bbox.size_y = h
            d.bbox = bbox

            # Class hypothesis
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(det.class_id)
            hyp.hypothesis.score = det.confidence
            d.results.append(hyp)

            # Encode class name + id in the detection id field
            d.id = f"{det.class_name}:{det.class_id}"

            array_msg.detections.append(d)

        return array_msg

    @staticmethod
    def _draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), (0, 255, 0), -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
            )
        return frame


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
