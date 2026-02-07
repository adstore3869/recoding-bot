"""데이터베이스 모듈 테스트"""

import time

import pytest

from src.database import TrackingDatabase


@pytest.fixture
def db(tmp_path):
    db_path = tmp_path / "test.db"
    return TrackingDatabase(db_url=f"sqlite:///{db_path}")


class TestTrackingDatabase:
    def test_upsert_person(self, db):
        db.upsert_person(
            global_id="P001",
            first_seen=time.time() - 3600,
            last_seen=time.time(),
            total_visits=3,
            features=[0.1, 0.2, 0.3],
            camera_history=["cam_01", "cam_02"],
        )
        person = db.get_person("P001")
        assert person is not None
        assert person["global_id"] == "P001"
        assert person["total_visits"] == 3

    def test_update_existing_person(self, db):
        now = time.time()
        db.upsert_person("P002", now - 100, now, 1)
        db.upsert_person("P002", now - 100, now, 5)
        person = db.get_person("P002")
        assert person["total_visits"] == 5

    def test_get_nonexistent_person(self, db):
        assert db.get_person("NONEXISTENT") is None

    def test_save_behavior_event(self, db):
        db.save_behavior_event(
            person_id="P001",
            camera_id="cam_01",
            behavior_type="entrance",
            timestamp=time.time(),
            zone_name="entrance_zone",
        )
        stats = db.get_behavior_stats(days=1)
        assert "entrance" in stats

    def test_batch_events(self, db):
        events = [
            {
                "person_id": "P001",
                "camera_id": "cam_01",
                "behavior_type": "entrance",
                "timestamp": time.time(),
            },
            {
                "person_id": "P002",
                "camera_id": "cam_02",
                "behavior_type": "payment",
                "timestamp": time.time(),
            },
        ]
        db.save_behavior_events_batch(events)
        stats = db.get_behavior_stats(days=1)
        assert stats.get("entrance", 0) >= 1
        assert stats.get("payment", 0) >= 1

    def test_visit_count(self, db):
        db.save_behavior_event("P001", "cam_01", "entrance", time.time())
        db.save_behavior_event("P002", "cam_01", "entrance", time.time())
        count = db.get_visit_count(days=1)
        assert count >= 2

    def test_person_features(self, db):
        db.upsert_person("P010", time.time(), time.time(), 1,
                         features=[0.5, 0.6, 0.7])
        features = db.get_all_person_features()
        assert "P010" in features
        assert features["P010"] == [0.5, 0.6, 0.7]

    def test_person_journey(self, db):
        now = time.time()
        db.save_behavior_event("P020", "cam_01", "entrance", now)
        db.save_behavior_event("P020", "cam_01", "interest", now + 10)
        db.save_behavior_event("P020", "cam_01", "payment", now + 60)
        journey = db.get_person_journey("P020")
        assert len(journey) == 3
        assert journey[0]["behavior_type"] == "entrance"
        assert journey[-1]["behavior_type"] == "payment"

    def test_zone_analytics(self, db):
        now = time.time()
        db.save_behavior_event("P030", "cam_01", "interest", now,
                               zone_name="interest_zone", duration=15.0)
        analytics = db.get_zone_analytics(days=1)
        assert "interest_zone" in analytics
