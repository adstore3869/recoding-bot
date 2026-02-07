"""행동 분석 모듈 테스트"""

import time

import pytest

from src.models import BehaviorType
from src.behavior import BehaviorAnalyzer


@pytest.fixture
def analyzer():
    zones = {
        "entrance_zone": [[0, 0], [200, 0], [200, 500], [0, 500]],
        "payment_zone": [[300, 200], [500, 200], [500, 400], [300, 400]],
        "interest_zone": [[600, 100], [800, 100], [800, 350], [600, 350]],
    }
    return BehaviorAnalyzer(
        zone_definitions=zones,
        dwell_time_threshold=5.0,
        interest_time_threshold=3.0,
    )


class TestBehaviorAnalyzer:
    def test_zone_initialization(self, analyzer):
        assert len(analyzer.zones) == 3

    def test_entrance_detection(self, analyzer):
        # 입구 존 내부 좌표
        events = analyzer.analyze(
            person_id="P001",
            camera_id="cam_01",
            bbox=(50.0, 200.0, 150.0, 450.0),
            timestamp=time.time(),
        )
        types = {e.behavior_type for e in events}
        assert BehaviorType.ENTRANCE in types

    def test_payment_zone_detection(self, analyzer):
        # 먼저 입장
        analyzer.analyze("P002", "cam_01", (50.0, 200.0, 150.0, 450.0), time.time())
        # 결제 구역으로 이동
        events = analyzer.analyze(
            person_id="P002",
            camera_id="cam_01",
            bbox=(350.0, 250.0, 450.0, 380.0),
            timestamp=time.time(),
        )
        types = {e.behavior_type for e in events}
        assert BehaviorType.PAYMENT in types

    def test_interest_zone_detection(self, analyzer):
        analyzer.analyze("P003", "cam_01", (50.0, 200.0, 150.0, 450.0), time.time())
        events = analyzer.analyze(
            person_id="P003",
            camera_id="cam_01",
            bbox=(650.0, 150.0, 750.0, 300.0),
            timestamp=time.time(),
        )
        types = {e.behavior_type for e in events}
        assert BehaviorType.INTEREST in types

    def test_person_state_tracking(self, analyzer):
        now = time.time()
        analyzer.analyze("P004", "cam_01", (100.0, 200.0, 180.0, 450.0), now)
        state = analyzer.get_person_state("P004")
        assert state is not None
        assert state.person_id == "P004"

    def test_zone_occupancy(self, analyzer):
        now = time.time()
        analyzer.analyze("P005", "cam_01", (100.0, 200.0, 180.0, 450.0), now)
        occupancy = analyzer.get_zone_occupancy()
        assert isinstance(occupancy, dict)

    def test_event_history(self, analyzer):
        now = time.time()
        analyzer.analyze("P006", "cam_01", (100.0, 200.0, 180.0, 450.0), now)
        events = analyzer.get_events_for_person("P006")
        assert len(events) > 0

    def test_multiple_persons(self, analyzer):
        now = time.time()
        analyzer.analyze("P007", "cam_01", (50.0, 200.0, 130.0, 450.0), now)
        analyzer.analyze("P008", "cam_01", (350.0, 250.0, 450.0, 380.0), now)
        all_events = analyzer.get_all_events()
        person_ids = {e.person_id for e in all_events}
        assert "P007" in person_ids
        assert "P008" in person_ids
