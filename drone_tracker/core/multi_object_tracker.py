"""
Multi-object tracker using Kalman filter prediction + IoU-based Hungarian matching.

Implements a lightweight SORT (Simple Online and Realtime Tracking) style tracker
optimised for aerial drone footage where objects may be small and fast-moving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from drone_tracker.core.yolo_detector import Detection


@dataclass
class Track:
    """Represents a single tracked object across frames."""
    track_id: int
    class_id: int
    class_name: str

    # Bounding box state: [x1, y1, x2, y2]
    bbox: np.ndarray

    # Kalman state: [x, y, w, h, vx, vy, vw, vh]
    _kf_state: np.ndarray = field(default=None, repr=False)
    _kf_P: np.ndarray = field(default=None, repr=False)

    hits: int = 1
    age: int = 0
    consecutive_misses: int = 0
    confidence: float = 1.0
    trajectory: List[Tuple[float, float]] = field(default_factory=list)

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        self._kf_state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=float)
        self._kf_P = np.eye(8, dtype=float) * 10.0
        self._kf_P[4:, 4:] *= 100.0  # high uncertainty on initial velocity
        self.trajectory.append((cx, cy))

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)

    def predict(self) -> np.ndarray:
        """Kalman predict step. Returns predicted [x1, y1, x2, y2]."""
        F = np.eye(8, dtype=float)
        for i in range(4):
            F[i, i + 4] = 1.0

        Q = np.eye(8, dtype=float)
        Q[:4, :4] *= 1.0
        Q[4:, 4:] *= 0.1

        self._kf_state = F @ self._kf_state
        self._kf_P = F @ self._kf_P @ F.T + Q
        self.age += 1

        cx, cy, w, h = self._kf_state[:4]
        w = max(w, 1.0)
        h = max(h, 1.0)
        self.bbox = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        return self.bbox

    def update(self, detection: Detection) -> None:
        """Kalman update step with a matched detection."""
        H = np.zeros((4, 8), dtype=float)
        H[:4, :4] = np.eye(4)

        R = np.eye(4, dtype=float)
        R[:2, :2] *= 1.0
        R[2:, 2:] *= 10.0

        x1, y1, x2, y2 = detection.x1, detection.y1, detection.x2, detection.y2
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        z = np.array([cx, cy, w, h], dtype=float)

        y_innov = z - H @ self._kf_state
        S = H @ self._kf_P @ H.T + R
        K = self._kf_P @ H.T @ np.linalg.inv(S)
        self._kf_state = self._kf_state + K @ y_innov
        self._kf_P = (np.eye(8) - K @ H) @ self._kf_P

        cx, cy, w, h = self._kf_state[:4]
        self.bbox = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        self.confidence = detection.confidence
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.hits += 1
        self.consecutive_misses = 0
        self.trajectory.append((cx, cy))
        if len(self.trajectory) > 50:
            self.trajectory.pop(0)


@dataclass
class TrackedObject:
    """Output from the tracker for a single object in a frame."""
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    age: int
    hits: int
    trajectory: List[Tuple[float, float]]

    @property
    def bbox_xywh(self) -> Tuple[float, float, float, float]:
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        return (self.x1 + w / 2, self.y1 + h / 2, w, h)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class MultiObjectTracker:
    """
    IoU-based multi-object tracker using Kalman filter prediction
    and Hungarian algorithm assignment.

    Works well for aerial/drone footage with occlusions and camera motion.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_misses: int = 5,
        min_hits_to_confirm: int = 2,
        class_aware: bool = True,
    ) -> None:
        """
        Args:
            iou_threshold: Minimum IoU for detection-track association.
            max_misses: Frames without match before a track is deleted.
            min_hits_to_confirm: Hits needed before reporting a track as confirmed.
            class_aware: If True, only match detections to tracks of the same class.
        """
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.min_hits_to_confirm = min_hits_to_confirm
        self.class_aware = class_aware

        self._tracks: Dict[int, Track] = {}
        self._next_id = 1
        self._frame_count = 0

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """
        Update tracker with new detections and return confirmed tracked objects.

        Args:
            detections: List of Detection objects from the current frame.

        Returns:
            List of TrackedObject for all confirmed, active tracks.
        """
        self._frame_count += 1

        # Predict all existing tracks forward
        for track in self._tracks.values():
            track.predict()

        if not detections:
            for track in self._tracks.values():
                track.consecutive_misses += 1
            self._prune_dead_tracks()
            return self._get_output()

        track_ids = list(self._tracks.keys())
        track_list = [self._tracks[tid] for tid in track_ids]

        # Build IoU cost matrix: rows=tracks, cols=detections
        iou_matrix = self._compute_iou_matrix(track_list, detections)

        # Apply class mask: infinite cost when classes differ
        if self.class_aware:
            for ti, track in enumerate(track_list):
                for di, det in enumerate(detections):
                    if track.class_id != det.class_id:
                        iou_matrix[ti, di] = 0.0

        matched_track_indices, matched_det_indices = self._hungarian_match(iou_matrix)

        matched_tracks = set()
        matched_dets = set()

        for ti, di in zip(matched_track_indices, matched_det_indices):
            if iou_matrix[ti, di] >= self.iou_threshold:
                self._tracks[track_ids[ti]].update(detections[di])
                matched_tracks.add(ti)
                matched_dets.add(di)

        # Unmatched tracks: increment miss count
        for ti, tid in enumerate(track_ids):
            if ti not in matched_tracks:
                self._tracks[tid].consecutive_misses += 1

        # Unmatched detections: spawn new tracks
        for di, det in enumerate(detections):
            if di not in matched_dets:
                self._spawn_track(det)

        self._prune_dead_tracks()
        return self._get_output()

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._frame_count = 0

    @property
    def active_track_count(self) -> int:
        return len(self._tracks)

    def _spawn_track(self, detection: Detection) -> None:
        bbox = np.array([detection.x1, detection.y1, detection.x2, detection.y2])
        track = Track(
            track_id=self._next_id,
            class_id=detection.class_id,
            class_name=detection.class_name,
            bbox=bbox,
            confidence=detection.confidence,
        )
        self._tracks[self._next_id] = track
        self._next_id += 1

    def _prune_dead_tracks(self) -> None:
        dead = [tid for tid, t in self._tracks.items() if t.consecutive_misses > self.max_misses]
        for tid in dead:
            del self._tracks[tid]

    def _get_output(self) -> List[TrackedObject]:
        output = []
        for track in self._tracks.values():
            if track.hits < self.min_hits_to_confirm and track.consecutive_misses > 0:
                continue
            x1, y1, x2, y2 = track.bbox
            output.append(
                TrackedObject(
                    track_id=track.track_id,
                    class_id=track.class_id,
                    class_name=track.class_name,
                    confidence=track.confidence,
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    age=track.age,
                    hits=track.hits,
                    trajectory=list(track.trajectory),
                )
            )
        return output

    @staticmethod
    def _compute_iou_matrix(tracks: List[Track], detections: List[Detection]) -> np.ndarray:
        if not tracks or not detections:
            return np.zeros((len(tracks), len(detections)))

        iou_matrix = np.zeros((len(tracks), len(detections)), dtype=float)
        for ti, track in enumerate(tracks):
            for di, det in enumerate(detections):
                iou_matrix[ti, di] = _iou(
                    track.bbox,
                    np.array([det.x1, det.y1, det.x2, det.y2]),
                )
        return iou_matrix

    @staticmethod
    def _hungarian_match(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if cost_matrix.size == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        return row_ind, col_ind


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    if inter_area == 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0.0
