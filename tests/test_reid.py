"""Re-ID 모듈 테스트 (모델 로딩 없이 로직만 검증)"""

import sys
from unittest.mock import MagicMock

# torch/torchvision이 없는 환경에서도 테스트할 수 있도록 mock
for mod in ["torch", "torch.nn", "torch.nn.functional", "torchvision",
            "torchvision.transforms", "torchvision.models"]:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pytest

from src.models import PersonIdentity
from src.reid import PersonReIdentifier


class TestPersonReIdentifier:
    def _make_reid(self, threshold=0.4):
        reid = PersonReIdentifier.__new__(PersonReIdentifier)
        reid._known_persons = {}
        reid._next_global_id = 1
        reid.distance_threshold = threshold
        return reid

    def test_cosine_distance_identical(self):
        reid = self._make_reid()
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        dist = reid._cosine_distance(a, b)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_cosine_distance_orthogonal(self):
        reid = self._make_reid()
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        dist = reid._cosine_distance(a, b)
        assert dist == pytest.approx(1.0, abs=1e-6)

    def test_cosine_distance_opposite(self):
        reid = self._make_reid()
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        dist = reid._cosine_distance(a, b)
        assert dist == pytest.approx(2.0, abs=1e-6)

    def test_export_import(self):
        reid = self._make_reid()

        reid._known_persons["PERSON_000001"] = PersonIdentity(
            global_id="PERSON_000001",
            features=np.array([0.5, 0.5, 0.5]),
            first_seen=1000.0,
            last_seen=2000.0,
            total_visits=3,
            camera_history=["cam_01"],
        )

        exported = reid.export_features()
        assert "PERSON_000001" in exported
        assert exported["PERSON_000001"]["total_visits"] == 3

        reid2 = self._make_reid()
        reid2.import_features(exported)
        assert "PERSON_000001" in reid2._known_persons
        assert reid2._known_persons["PERSON_000001"].total_visits == 3

    def test_identify_new_person(self):
        reid = self._make_reid()
        features = [np.array([0.1, 0.2, 0.3, 0.4, 0.5])]
        ids = reid.identify(features, "cam_01")
        assert len(ids) == 1
        assert ids[0] == "PERSON_000001"
        assert reid.get_person_count() == 1

    def test_identify_matching_person(self):
        reid = self._make_reid(threshold=0.5)
        feat = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        feat_norm = feat / np.linalg.norm(feat)

        reid.identify([feat_norm.copy()], "cam_01")

        similar_feat = feat_norm + np.random.randn(5) * 0.01
        similar_feat /= np.linalg.norm(similar_feat)
        ids = reid.identify([similar_feat], "cam_02")
        assert ids[0] == "PERSON_000001"
        assert reid.get_person_count() == 1

    def test_identify_different_person(self):
        reid = self._make_reid(threshold=0.3)
        feat1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        feat2 = np.array([0.0, 0.0, 0.0, 0.0, 1.0])

        reid.identify([feat1], "cam_01")
        ids = reid.identify([feat2], "cam_01")
        assert ids[0] == "PERSON_000002"
        assert reid.get_person_count() == 2

    def test_camera_history_updated(self):
        reid = self._make_reid(threshold=0.5)
        feat = np.array([0.5, 0.5, 0.5])
        feat /= np.linalg.norm(feat)

        reid.identify([feat.copy()], "cam_01")
        reid.identify([feat.copy()], "cam_02")

        person = reid.get_person("PERSON_000001")
        assert "cam_01" in person.camera_history
        assert "cam_02" in person.camera_history
