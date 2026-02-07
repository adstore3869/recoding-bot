"""트래커 모듈 테스트"""

import numpy as np
import pytest

from src.models import Detection
from src.tracker import MultiObjectTracker, KalmanTrack, iou, SimpleKalmanFilter


def make_detection(x1, y1, x2, y2, conf=0.9):
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_id=0)


class TestIoU:
    def test_perfect_overlap(self):
        a = np.array([0, 0, 100, 100])
        b = np.array([0, 0, 100, 100])
        assert iou(a, b) == pytest.approx(1.0)

    def test_no_overlap(self):
        a = np.array([0, 0, 50, 50])
        b = np.array([100, 100, 200, 200])
        assert iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = np.array([0, 0, 100, 100])
        b = np.array([50, 50, 150, 150])
        result = iou(a, b)
        assert 0.0 < result < 1.0


class TestKalmanTrack:
    def test_creation(self):
        det = make_detection(10, 20, 50, 80)
        track = KalmanTrack(det)
        assert track.hits == 1
        assert track.time_since_update == 0

    def test_predict(self):
        det = make_detection(10, 20, 50, 80)
        track = KalmanTrack(det)
        bbox = track.predict()
        assert len(bbox) == 4
        assert track.age == 1

    def test_update(self):
        det1 = make_detection(10, 20, 50, 80)
        track = KalmanTrack(det1)
        track.predict()
        det2 = make_detection(12, 22, 52, 82)
        track.update(det2)
        assert track.hits == 2
        assert track.time_since_update == 0


class TestMultiObjectTracker:
    def test_empty_update(self):
        tracker = MultiObjectTracker(min_hits=1)
        results = tracker.update([])
        assert results == []

    def test_single_detection(self):
        tracker = MultiObjectTracker(min_hits=1)
        dets = [make_detection(10, 20, 50, 80)]
        results = tracker.update(dets)
        assert len(results) == 1
        assert results[0].track_id > 0

    def test_multiple_detections(self):
        tracker = MultiObjectTracker(min_hits=1)
        dets = [
            make_detection(10, 20, 50, 80),
            make_detection(200, 200, 300, 350),
        ]
        results = tracker.update(dets)
        assert len(results) == 2
        ids = {r.track_id for r in results}
        assert len(ids) == 2  # 고유 ID

    def test_tracking_continuity(self):
        tracker = MultiObjectTracker(min_hits=1)
        # 프레임 1
        dets1 = [make_detection(100, 100, 200, 200)]
        r1 = tracker.update(dets1)
        # 프레임 2: 약간 이동
        dets2 = [make_detection(105, 105, 205, 205)]
        r2 = tracker.update(dets2)
        assert r1[0].track_id == r2[0].track_id

    def test_track_removal(self):
        tracker = MultiObjectTracker(max_age=2, min_hits=1)
        dets = [make_detection(100, 100, 200, 200)]
        tracker.update(dets)
        # 감지 없는 프레임 반복
        tracker.update([])
        tracker.update([])
        tracker.update([])
        # max_age 초과로 트랙 제거됨
        assert len(tracker.tracks) == 0

    def test_reset(self):
        tracker = MultiObjectTracker(min_hits=1)
        tracker.update([make_detection(10, 20, 50, 80)])
        tracker.reset()
        assert len(tracker.tracks) == 0
