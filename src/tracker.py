"""
DeepSORT 기반 다중 객체 추적 모듈
- 칼만 필터 + 헝가리안 알고리즘으로 트랙 관리
- 각 트랙에 고유 ID 부여
"""

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.models import Detection

logger = logging.getLogger(__name__)


class SimpleKalmanFilter:
    """경량 칼만 필터 구현 (filterpy 대체)"""

    def __init__(self, dim_x: int, dim_z: int):
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.x = np.zeros((dim_x, 1))          # 상태 벡터
        self.P = np.eye(dim_x)                  # 공분산 행렬
        self.F = np.eye(dim_x)                  # 상태 전이 행렬
        self.H = np.zeros((dim_z, dim_x))       # 관측 행렬
        self.R = np.eye(dim_z)                  # 관측 노이즈
        self.Q = np.eye(dim_x)                  # 프로세스 노이즈

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray):
        z = z.reshape(self.dim_z, 1)
        y = z - self.H @ self.x                 # 잔차
        S = self.H @ self.P @ self.H.T + self.R # 잔차 공분산
        K = self.P @ self.H.T @ np.linalg.inv(S) # 칼만 이득
        self.x = self.x + K @ y
        I = np.eye(self.dim_x)
        self.P = (I - K @ self.H) @ self.P


def iou(bb_a: np.ndarray, bb_b: np.ndarray) -> float:
    """두 바운딩 박스 간 IoU 계산"""
    x1 = max(bb_a[0], bb_b[0])
    y1 = max(bb_a[1], bb_b[1])
    x2 = min(bb_a[2], bb_b[2])
    y2 = min(bb_a[3], bb_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (bb_a[2] - bb_a[0]) * (bb_a[3] - bb_a[1])
    area_b = (bb_b[2] - bb_b[0]) * (bb_b[3] - bb_b[1])
    union = area_a + area_b - inter

    if union <= 0:
        return 0.0
    return inter / union


def iou_cost_matrix(tracks: list, detections: list[Detection]) -> np.ndarray:
    """트랙과 감지 간 IoU 비용 행렬"""
    n_tracks = len(tracks)
    n_dets = len(detections)
    cost = np.zeros((n_tracks, n_dets))

    for t, track in enumerate(tracks):
        predicted_bbox = track.predict()
        for d, det in enumerate(detections):
            cost[t, d] = 1.0 - iou(predicted_bbox, np.array(det.bbox))

    return cost


class KalmanTrack:
    """칼만 필터 기반 단일 객체 트랙"""

    _next_id = 1

    def __init__(self, detection: Detection):
        self.id = KalmanTrack._next_id
        KalmanTrack._next_id += 1

        self.kf = SimpleKalmanFilter(dim_x=7, dim_z=4)
        # 상태: [x_center, y_center, area, aspect_ratio, vx, vy, va]
        # 관측: [x_center, y_center, area, aspect_ratio]
        self.kf.F = np.eye(7)
        self.kf.F[0, 4] = 1.0
        self.kf.F[1, 5] = 1.0
        self.kf.F[2, 6] = 1.0

        self.kf.H = np.zeros((4, 7))
        self.kf.H[0, 0] = 1.0
        self.kf.H[1, 1] = 1.0
        self.kf.H[2, 2] = 1.0
        self.kf.H[3, 3] = 1.0

        self.kf.R *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[4:, 4:] *= 0.01

        z = self._bbox_to_z(detection.bbox)
        self.kf.x[:4] = z.reshape(4, 1)

        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.confidence = detection.confidence

    @staticmethod
    def _bbox_to_z(bbox: tuple[float, float, float, float]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = (x2 - x1) * (y2 - y1)
        ratio = (x2 - x1) / max(y2 - y1, 1e-6)
        return np.array([cx, cy, area, ratio])

    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> np.ndarray:
        cx, cy, area, ratio = z
        w = np.sqrt(max(area * ratio, 0))
        h = max(area / max(w, 1e-6), 0)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self) -> np.ndarray:
        if self.kf.x[2] + self.kf.x[6] <= 0:
            self.kf.x[6] = 0.0
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self._z_to_bbox(self.kf.x[:4].flatten())

    def update(self, detection: Detection):
        z = self._bbox_to_z(detection.bbox)
        self.kf.update(z)
        self.hits += 1
        self.time_since_update = 0
        self.confidence = detection.confidence

    def get_bbox(self) -> np.ndarray:
        return self._z_to_bbox(self.kf.x[:4].flatten())


@dataclass
class TrackInfo:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    age: int
    hits: int


class MultiObjectTracker:
    """DeepSORT 스타일 다중 객체 추적기"""

    def __init__(self, max_age: int = 70, min_hits: int = 3,
                 iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: list[KalmanTrack] = []

    def update(self, detections: list[Detection]) -> list[TrackInfo]:
        # 기존 트랙 예측
        for track in self.tracks:
            track.predict()

        if len(self.tracks) > 0 and len(detections) > 0:
            cost_matrix = iou_cost_matrix(self.tracks, detections)
            row_indices, col_indices = linear_sum_assignment(cost_matrix)

            matched_tracks = set()
            matched_dets = set()

            for r, c in zip(row_indices, col_indices):
                if cost_matrix[r, c] > (1.0 - self.iou_threshold):
                    continue
                self.tracks[r].update(detections[c])
                matched_tracks.add(r)
                matched_dets.add(c)

            # 매칭되지 않은 감지 → 새 트랙 생성
            for d in range(len(detections)):
                if d not in matched_dets:
                    self.tracks.append(KalmanTrack(detections[d]))
        elif len(detections) > 0:
            for det in detections:
                self.tracks.append(KalmanTrack(det))

        # 오래된 트랙 제거
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 확정된 트랙만 반환
        results = []
        for track in self.tracks:
            if track.hits >= self.min_hits and track.time_since_update == 0:
                bbox = track.get_bbox()
                results.append(TrackInfo(
                    track_id=track.id,
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    confidence=track.confidence,
                    age=track.age,
                    hits=track.hits,
                ))

        return results

    def reset(self):
        self.tracks.clear()
        KalmanTrack._next_id = 1
