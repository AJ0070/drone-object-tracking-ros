"""
ROS2 Tracking Node

Subscribes to raw detections from the detection node and runs the
multi-object tracker to assign persistent track IDs across frames.
Publishes tracked objects for downstream robotics integration.

Topics
------
Subscribed:
  /drone/detections         (vision_msgs/Detection2DArray)

Published:
  /drone/tracked_objects    (vision_msgs/Detection2DArray) -- with track IDs in .id
  /drone/tracked_objects/count  (std_msgs/Int32)
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import Int32
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    BoundingBox2D,
    ObjectHypothesisWithPose,
)

from drone_tracker.core.multi_object_tracker import MultiObjectTracker, TrackedObject
from drone_tracker.core.yolo_detector import Detection


class TrackingNode(Node):
    """Multi-object tracking node that wraps detection results with persistent IDs."""

    def __init__(self) -> None:
        super().__init__("tracking_node")

        # Parameters
        self.declare_parameter("iou_threshold", 0.3)
        self.declare_parameter("max_misses", 5)
        self.declare_parameter("min_hits_to_confirm", 2)
        self.declare_parameter("class_aware_matching", True)

        iou_threshold = self.get_parameter("iou_threshold").value
        max_misses = self.get_parameter("max_misses").value
        min_hits = self.get_parameter("min_hits_to_confirm").value
        class_aware = self.get_parameter("class_aware_matching").value

        self._tracker = MultiObjectTracker(
            iou_threshold=iou_threshold,
            max_misses=max_misses,
            min_hits_to_confirm=min_hits,
            class_aware=class_aware,
        )

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._detection_sub = self.create_subscription(
            Detection2DArray,
            "/drone/detections",
            self._detection_callback,
            10,
        )

        self._tracked_pub = self.create_publisher(
            Detection2DArray, "/drone/tracked_objects", 10
        )
        self._count_pub = self.create_publisher(
            Int32, "/drone/tracked_objects/count", 10
        )

        self.get_logger().info(
            f"TrackingNode ready — IoU: {iou_threshold}, max_misses: {max_misses}, "
            f"min_hits: {min_hits}"
        )

    def _detection_callback(self, msg: Detection2DArray) -> None:
        detections = self._parse_detection_array(msg)
        tracked_objects = self._tracker.update(detections)

        tracked_msg = self._build_tracked_msg(tracked_objects, msg.header)
        self._tracked_pub.publish(tracked_msg)

        count_msg = Int32()
        count_msg.data = len(tracked_objects)
        self._count_pub.publish(count_msg)

        if tracked_objects:
            self.get_logger().debug(
                f"Tracking {len(tracked_objects)} objects "
                f"({self._tracker.active_track_count} active tracks)"
            )

    @staticmethod
    def _parse_detection_array(msg: Detection2DArray) -> list[Detection]:
        detections: list[Detection] = []
        for d in msg.detections:
            cx = d.bbox.center.position.x
            cy = d.bbox.center.position.y
            w = d.bbox.size_x
            h = d.bbox.size_y

            conf = d.results[0].hypothesis.score if d.results else 0.0
            cls_id_str = d.results[0].hypothesis.class_id if d.results else "0"
            try:
                cls_id = int(cls_id_str)
            except ValueError:
                cls_id = 0

            # Decode "class_name:class_id" from detection id field
            cls_name = cls_id_str
            if ":" in d.id:
                parts = d.id.split(":", 1)
                cls_name = parts[0]
                try:
                    cls_id = int(parts[1])
                except ValueError:
                    pass

            detections.append(
                Detection(
                    x1=cx - w / 2,
                    y1=cy - h / 2,
                    x2=cx + w / 2,
                    y2=cy + h / 2,
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
        return detections

    @staticmethod
    def _build_tracked_msg(tracked: list[TrackedObject], header) -> Detection2DArray:
        array_msg = Detection2DArray()
        array_msg.header = header

        for obj in tracked:
            d = Detection2D()
            d.header = header

            bbox = BoundingBox2D()
            cx, cy, w, h = obj.bbox_xywh
            bbox.center.position.x = cx
            bbox.center.position.y = cy
            bbox.size_x = w
            bbox.size_y = h
            d.bbox = bbox

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(obj.class_id)
            hyp.hypothesis.score = obj.confidence
            d.results.append(hyp)

            # Track ID encoded in the id field: "track_id:class_name:class_id"
            d.id = f"{obj.track_id}:{obj.class_name}:{obj.class_id}"

            array_msg.detections.append(d)

        return array_msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
