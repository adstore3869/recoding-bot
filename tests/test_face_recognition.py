"""얼굴 인식 모듈 테스트"""

import os
import json
import time

import cv2
import numpy as np
import pytest

from src.face_recognition import (
    FaceDetector, FaceEmbedder, FaceRecognizer, FaceRecord,
)


class TestFaceEmbedder:
    def test_histogram_embedding(self):
        """히스토그램 기반 임베딩 추출 테스트"""
        embedder = FaceEmbedder()
        # 가짜 얼굴 이미지 생성
        face = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        embedding = embedder.extract(face)
        assert embedding is not None
        assert len(embedding) > 0
        # L2 정규화 확인
        norm = np.linalg.norm(embedding)
        assert norm == pytest.approx(1.0, abs=0.01)

    def test_different_faces_different_embeddings(self):
        embedder = FaceEmbedder()
        face1 = np.zeros((64, 64, 3), dtype=np.uint8)
        face1[:32, :, 0] = 255  # 상반부 빨강
        face2 = np.zeros((64, 64, 3), dtype=np.uint8)
        face2[:, :32, 2] = 255  # 좌반부 파랑

        e1 = embedder.extract(face1)
        e2 = embedder.extract(face2)
        # 다른 이미지 → 다른 임베딩
        sim = np.dot(e1, e2)
        assert sim < 0.99


class TestFaceRecognizer:
    @pytest.fixture
    def recognizer(self, tmp_path):
        return FaceRecognizer(
            similarity_threshold=0.5,
            min_face_size=20,
            snapshot_dir=str(tmp_path / "faces"),
        )

    def test_cosine_similarity(self, recognizer):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        assert recognizer._cosine_similarity(a, b) == pytest.approx(1.0)

    def test_cosine_similarity_orthogonal(self, recognizer):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert recognizer._cosine_similarity(a, b) == pytest.approx(0.0)

    def test_register_new_face(self, recognizer):
        """새 얼굴 등록"""
        # FaceRecognizer의 내부 메서드를 직접 테스트
        face = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        result = recognizer._identify_face(face, (10, 10, 74, 74), "cam_01", time.time())
        assert result is not None
        assert result["is_new"] is True
        assert result["face_id"] == "FACE_000001"
        assert result["sample_count"] == 1
        assert recognizer.get_face_count() == 1

    def test_progressive_learning(self, recognizer):
        """점진적 학습: 같은 얼굴을 반복 입력하면 신뢰도 상승"""
        face = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        now = time.time()

        # 첫 등록
        r1 = recognizer._identify_face(face, (10, 10, 74, 74), "cam_01", now)
        assert r1["is_new"] is True
        initial_confidence = r1["confidence"]

        # 동일 얼굴 반복 입력 (약간의 변형 추가)
        for i in range(20):
            noisy = face.copy()
            noisy = np.clip(noisy + np.random.randint(-5, 5, face.shape), 0, 255).astype(np.uint8)
            r = recognizer._identify_face(noisy, (10, 10, 74, 74), "cam_01", now + i)

        rec = recognizer.get_face("FACE_000001")
        assert rec is not None
        assert rec.sample_count > 1
        # 신뢰도가 올라갔는지 확인
        assert rec.confidence_score > initial_confidence

    def test_different_faces_get_different_ids(self, recognizer):
        """전혀 다른 얼굴은 다른 ID를 받아야 함"""
        # 구조적으로 매우 다른 두 이미지 (패턴 + 색상 모두 다름)
        rng = np.random.RandomState(42)
        face1 = rng.randint(0, 100, (64, 64, 3), dtype=np.uint8)
        face1[:32, :, :] = 200  # 상반부 밝음

        face2 = rng.randint(150, 255, (64, 64, 3), dtype=np.uint8)
        face2[32:, :, :] = 20  # 하반부 어두움

        # 낮은 임계값으로 새 recognizer 사용
        strict = FaceRecognizer(
            similarity_threshold=0.95,  # 매우 엄격한 매칭
            min_face_size=20,
            snapshot_dir=recognizer.snapshot_dir,
        )

        now = time.time()
        r1 = strict._identify_face(face1, (10, 10, 74, 74), "cam_01", now)
        r2 = strict._identify_face(face2, (100, 100, 164, 164), "cam_01", now + 1)

        assert r1["face_id"] != r2["face_id"]
        assert strict.get_face_count() == 2

    def test_export_import(self, recognizer, tmp_path):
        """DB 내보내기/가져오기"""
        face = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        recognizer._identify_face(face, (10, 10, 74, 74), "cam_01", time.time())

        exported = recognizer.export_db()
        assert "FACE_000001" in exported

        # 새 recognizer에 가져오기
        r2 = FaceRecognizer(
            similarity_threshold=0.5,
            snapshot_dir=str(tmp_path / "faces2"),
        )
        r2.import_db(exported)
        assert r2.get_face_count() == 1
        assert r2.get_face("FACE_000001") is not None

    def test_file_save_load(self, recognizer, tmp_path):
        """파일 저장/로드"""
        face = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        recognizer._identify_face(face, (10, 10, 74, 74), "cam_01", time.time())

        db_path = str(tmp_path / "test_face_db.json")
        recognizer.save_to_file(db_path)
        assert os.path.exists(db_path)

        r2 = FaceRecognizer(
            similarity_threshold=0.5,
            snapshot_dir=str(tmp_path / "faces3"),
        )
        r2.load_from_file(db_path)
        assert r2.get_face_count() == 1

    def test_recognition_stats(self, recognizer):
        """통계 조회"""
        stats = recognizer.get_recognition_stats()
        assert stats["total"] == 0

        face = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        recognizer._identify_face(face, (10, 10, 74, 74), "cam_01", time.time())

        stats = recognizer.get_recognition_stats()
        assert stats["total"] == 1
        assert stats["avg_samples"] >= 1

    def test_camera_history(self, recognizer):
        """카메라 이력 추적"""
        face = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        now = time.time()
        recognizer._identify_face(face, (10, 10, 74, 74), "cam_01", now)
        recognizer._identify_face(face, (10, 10, 74, 74), "cam_02", now + 1)

        rec = recognizer.get_face("FACE_000001")
        assert "cam_01" in rec.camera_history
        assert "cam_02" in rec.camera_history
