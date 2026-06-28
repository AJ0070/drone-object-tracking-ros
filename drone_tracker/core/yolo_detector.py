"""YOLO-based object detector wrapping the Ultralytics API.

For aerial/drone footage, use detect_tiled() (requires `pip install sahi`)
which slices large frames into overlapping tiles before inference — critical
for catching small objects that disappear at standard 640px input resolution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single object detection result."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def bbox_xywh(self) -> tuple[float, float, float, float]:
        """Returns (center_x, center_y, width, height)."""
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        return (self.x1 + w / 2, self.y1 + h / 2, w, h)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class DetectionResult:
    """Container for all detections in a single frame."""
    detections: List[Detection] = field(default_factory=list)
    frame_id: int = 0
    inference_ms: float = 0.0
    tiled: bool = False

    def __len__(self) -> int:
        return len(self.detections)

    def filter_by_class(self, class_ids: List[int]) -> "DetectionResult":
        filtered = [d for d in self.detections if d.class_id in class_ids]
        return DetectionResult(filtered, self.frame_id, self.inference_ms, self.tiled)

    def filter_by_confidence(self, threshold: float) -> "DetectionResult":
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return DetectionResult(filtered, self.frame_id, self.inference_ms, self.tiled)


class YOLODetector:
    """
    Wraps Ultralytics YOLOv8/v11 for aerial object detection.

    Two inference modes:
      detect()       — standard single-pass inference (fast, misses tiny objects)
      detect_tiled() — SAHI sliced inference (slower, much better for small/far objects)

    For 4K drone footage with small targets, detect_tiled() is strongly recommended.
    """

    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        target_classes: Optional[List[int]] = None,
        imgsz: int = 1280,
    ) -> None:
        """
        Args:
            model_path: Path to .pt weights or model name ('yolov8s.pt', 'visdrone.pt', …).
            confidence_threshold: Min confidence. Lower (0.25–0.35) suits aerial footage.
            iou_threshold: NMS IoU threshold.
            device: 'cpu', 'cuda', '0', etc.
            target_classes: If set, only return these COCO/VisDrone class IDs.
            imgsz: Inference resolution. 1280 retains more detail than 640 on 4K sources.
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes
        self.imgsz = imgsz
        self._frame_id = 0

        self.device = self._resolve_device(device)
        logger.info(f"Loading YOLO model: {model_path} on {self.device}")
        self._model = self._load_model(model_path)
        logger.info("YOLO model loaded successfully")

        # SAHI detection model — built lazily on first detect_tiled() call
        self._sahi_model = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        Standard single-pass YOLO inference on a BGR frame.

        Fast but struggles with small objects in high-resolution aerial footage.
        Prefer detect_tiled() for drone footage.
        """
        import time

        self._frame_id += 1
        t0 = time.perf_counter()

        results = self._model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            classes=self.target_classes,
        )

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            detections=self._parse_ultralytics(results),
            frame_id=self._frame_id,
            inference_ms=inference_ms,
            tiled=False,
        )

    def detect_tiled(
        self,
        frame: np.ndarray,
        slice_size: int = 640,
        overlap_ratio: float = 0.2,
    ) -> DetectionResult:
        """
        SAHI sliced inference — tiles the frame and merges results with NMS.

        Dramatically improves recall for small/distant objects in 4K aerial footage.
        Requires: pip install sahi

        Args:
            frame: BGR numpy array.
            slice_size: Tile side length in pixels (640 or 512 recommended).
            overlap_ratio: Fraction of overlap between adjacent tiles (0.1–0.3).
        """
        import time

        self._frame_id += 1
        self._ensure_sahi_model()

        try:
            from sahi.predict import get_sliced_prediction
        except ImportError:
            logger.warning("sahi not installed — falling back to standard detect(). "
                           "Install with: pip install sahi")
            return self.detect(frame)

        t0 = time.perf_counter()

        # SAHI expects RGB
        frame_rgb = frame[:, :, ::-1]

        result = get_sliced_prediction(
            image=frame_rgb,
            detection_model=self._sahi_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
            verbose=0,
            postprocess_type="NMM",          # Non-Maximum Merging handles tile edges better
            postprocess_match_metric="IOU",
            postprocess_match_threshold=self.iou_threshold,
        )

        inference_ms = (time.perf_counter() - t0) * 1000.0
        detections = self._parse_sahi(result)

        # Apply class filter (SAHI doesn't support it natively)
        if self.target_classes is not None:
            detections = [d for d in detections if d.class_id in self.target_classes]

        return DetectionResult(
            detections=detections,
            frame_id=self._frame_id,
            inference_ms=inference_ms,
            tiled=True,
        )

    def warmup(self, imgsz: Optional[int] = None) -> None:
        """Run a dummy forward pass to warm up model."""
        size = imgsz or min(self.imgsz, 640)
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        self.detect(dummy)
        logger.info("YOLO warmup complete")

    @property
    def class_names(self) -> dict:
        return self._model.names if self._model else {}

    # ── Internal ───────────────────────────────────────────────────────────────

    def _load_model(self, model_path: str):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is required. Install with: pip install ultralytics"
            )
        return YOLO(model_path)

    def _ensure_sahi_model(self) -> None:
        if self._sahi_model is not None:
            return
        try:
            from sahi import AutoDetectionModel
        except ImportError:
            return

        self._sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model=self._model,
            confidence_threshold=self.confidence_threshold,
            device=self.device,
        )
        logger.info("SAHI detection model initialised")

    @staticmethod
    def _resolve_device(requested: str) -> str:
        import torch
        cuda_requested = requested.lower() in ("cuda", "gpu") or requested.isdigit()
        if cuda_requested and not torch.cuda.is_available():
            logger.warning(
                f"Device '{requested}' requested but CUDA is not available "
                "(torch likely installed without CUDA support). Falling back to CPU."
            )
            return "cpu"
        return requested

    @staticmethod
    def _parse_ultralytics(results) -> List[Detection]:
        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            names = result.names
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                detections.append(Detection(
                    x1=float(xyxy[0]), y1=float(xyxy[1]),
                    x2=float(xyxy[2]), y2=float(xyxy[3]),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=names.get(cls_id, f"class_{cls_id}"),
                ))
        return detections

    @staticmethod
    def _parse_sahi(result) -> List[Detection]:
        detections: List[Detection] = []
        for obj in result.object_prediction_list:
            bbox = obj.bbox
            detections.append(Detection(
                x1=float(bbox.minx), y1=float(bbox.miny),
                x2=float(bbox.maxx), y2=float(bbox.maxy),
                confidence=float(obj.score.value),
                class_id=int(obj.category.id),
                class_name=str(obj.category.name),
            ))
        return detections
