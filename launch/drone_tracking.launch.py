"""
ROS2 launch file for the full drone object detection and tracking pipeline.

Launches three nodes:
  1. detection_node  -- YOLO inference on raw camera frames
  2. tracking_node   -- Multi-object tracking across frames
  3. visualization_node -- Annotated output image for monitoring

Usage:
  ros2 launch drone_tracker drone_tracking.launch.py
  ros2 launch drone_tracker drone_tracking.launch.py model_path:=yolov8s.pt device:=cuda
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    # ── Launch arguments ───────────────────────────────────────────────────────
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="yolov8n.pt",
        description="Path to YOLO weights file (e.g. yolov8n.pt, yolov8s.pt, custom.pt)",
    )
    device_arg = DeclareLaunchArgument(
        "device",
        default_value="cpu",
        description="Inference device: 'cpu', 'cuda', '0', '1', etc.",
    )
    confidence_arg = DeclareLaunchArgument(
        "confidence_threshold",
        default_value="0.5",
        description="Minimum detection confidence score (0–1)",
    )
    image_topic_arg = DeclareLaunchArgument(
        "image_topic",
        default_value="/drone/camera/image_raw",
        description="Input camera image topic",
    )
    imgsz_arg = DeclareLaunchArgument(
        "imgsz",
        default_value="640",
        description="YOLO inference image size",
    )

    config_file = PathJoinSubstitution(
        [FindPackageShare("drone_tracker"), "config", "params.yaml"]
    )

    # ── Nodes ──────────────────────────────────────────────────────────────────
    detection_node = Node(
        package="drone_tracker",
        executable="detection_node",
        name="detection_node",
        output="screen",
        parameters=[
            config_file,
            {
                "model_path": LaunchConfiguration("model_path"),
                "device": LaunchConfiguration("device"),
                "confidence_threshold": LaunchConfiguration("confidence_threshold"),
                "image_topic": LaunchConfiguration("image_topic"),
                "imgsz": LaunchConfiguration("imgsz"),
            },
        ],
        remappings=[],
    )

    tracking_node = Node(
        package="drone_tracker",
        executable="tracking_node",
        name="tracking_node",
        output="screen",
        parameters=[config_file],
    )

    visualization_node = Node(
        package="drone_tracker",
        executable="visualization_node",
        name="visualization_node",
        output="screen",
        parameters=[config_file],
    )

    return LaunchDescription(
        [
            model_path_arg,
            device_arg,
            confidence_arg,
            image_topic_arg,
            imgsz_arg,
            LogInfo(msg="Launching Drone Object Detection and Tracking Pipeline"),
            detection_node,
            tracking_node,
            visualization_node,
        ]
    )
