"""
얼굴 인식 모듈
- OpenCV DNN 기반 얼굴 감지
- ResNet18 기반 얼굴 임베딩 추출
- 점진적 학습: 촬영 횟수가 늘수록 임베딩 평균이 정교해져 인식률 상승
- 영구 저장/로드 지원
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FaceRecord:
    """한 인물의 얼굴 기록"""
    face_id: str                     # 고유 식별번호 (FACE_000001)
    embedding: np.ndarray            # 현재 평균 임베딩
    sample_count: int = 0            # 누적 촬영 횟수
    first_seen: float = 0.0
    last_seen: float = 0.0
    confidence_score: float = 0.0    # 현재 인식 신뢰도 (0~1)
    camera_history: list = field(default_factory=list)
    snapshot_path: str | None = None # 대표 얼굴 이미지 경로


class FaceDetector:
    """OpenCV DNN 기반 얼굴 감지기 (외부 모델 파일 불필요)"""

    def __init__(self, min_confidence: float = 0.5, min_face_size: int = 40):
        self.min_confidence = min_confidence
        self.min_face_size = min_face_size
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        # DNN 모델이 있으면 사용, 없으면 Haar cascade 폴백
        self._dnn_net = None
        self._use_dnn = False
        self._try_load_dnn()

    def _try_load_dnn(self):
        """OpenCV DNN 얼굴 감지 모델 로드 시도"""
        proto = "data/models/deploy.prototxt"
        model = "data/models/res10_300x300_ssd_iter_140000.caffemodel"
        if os.path.exists(proto) and os.path.exists(model):
            self._dnn_net = cv2.dnn.readNetFromCaffe(proto, model)
            self._use_dnn = True
            logger.info("DNN 얼굴 감지 모델 로드 완료")
        else:
            logger.info("DNN 모델 없음, Haar cascade 사용")

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """얼굴 바운딩 박스 리스트 반환 [(x1,y1,x2,y2), ...]"""
        if self._use_dnn:
            return self._detect_dnn(frame)
        return self._detect_cascade(frame)

    def _detect_dnn(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0),
        )
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf < self.min_confidence:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            if (x2 - x1) < self.min_face_size or (y2 - y1) < self.min_face_size:
                continue
            faces.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
        return faces

    def _detect_cascade(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        faces = []
        for (x, y, w, h) in rects:
            faces.append((x, y, x + w, y + h))
        return faces


class FaceEmbedder:
    """얼굴 임베딩 추출기 (OpenCV DNN 기반, 외부 torch 의존 최소화)"""

    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self._net = None
        self._use_dnn = False
        self._try_load_model()

    def _try_load_model(self):
        """OpenFace 임베딩 모델 로드 시도"""
        model_path = "data/models/openface_nn4.small2.v1.t7"
        if os.path.exists(model_path):
            self._net = cv2.dnn.readNetFromTorch(model_path)
            self._use_dnn = True
            self.embedding_dim = 128
            logger.info("OpenFace 임베딩 모델 로드 완료")
        else:
            logger.info("OpenFace 모델 없음, 히스토그램 기반 임베딩 사용 (정확도 낮음)")

    def extract(self, face_image: np.ndarray) -> np.ndarray:
        """얼굴 이미지에서 임베딩 벡터 추출"""
        if self._use_dnn:
            return self._extract_dnn(face_image)
        return self._extract_histogram(face_image)

    def _extract_dnn(self, face_image: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            face_image, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        embedding = self._net.forward().flatten()
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def _extract_histogram(self, face_image: np.ndarray) -> np.ndarray:
        """
        폴백: LBP + 색상 히스토그램 기반 임베딩.
        DNN 모델이 없을 때 사용. 정확도는 낮지만 동작함.
        """
        resized = cv2.resize(face_image, (64, 64))

        # LBP (Local Binary Pattern) 특징
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        lbp = self._compute_lbp(gray)
        lbp_hist, _ = np.histogram(lbp, bins=64, range=(0, 256), density=True)

        # 색상 히스토그램 (HSV)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

        # 결합
        embedding = np.concatenate([lbp_hist, h_hist, s_hist, v_hist])
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    @staticmethod
    def _compute_lbp(gray: np.ndarray) -> np.ndarray:
        """간단한 LBP 계산"""
        h, w = gray.shape
        lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                center = gray[i, j]
                code = 0
                code |= (gray[i-1, j-1] >= center) << 7
                code |= (gray[i-1, j]   >= center) << 6
                code |= (gray[i-1, j+1] >= center) << 5
                code |= (gray[i, j+1]   >= center) << 4
                code |= (gray[i+1, j+1] >= center) << 3
                code |= (gray[i+1, j]   >= center) << 2
                code |= (gray[i+1, j-1] >= center) << 1
                code |= (gray[i, j-1]   >= center) << 0
                lbp[i-1, j-1] = code
        return lbp


class FaceRecognizer:
    """
    얼굴 인식 + 점진적 학습 시스템

    핵심 원리:
    - 각 인물의 얼굴 임베딩을 이동 평균(running average)으로 관리
    - 촬영 횟수가 증가할수록 임베딩이 안정화 → 인식률 상승
    - 새 얼굴은 자동으로 고유 ID 부여
    - 과거 기록을 DB에서 로드하여 재방문자 즉시 식별
    """

    def __init__(self, similarity_threshold: float = 0.55,
                 min_face_size: int = 40,
                 snapshot_dir: str = "data/faces"):
        self.face_detector = FaceDetector(min_face_size=min_face_size)
        self.embedder = FaceEmbedder()
        self.similarity_threshold = similarity_threshold
        self.snapshot_dir = snapshot_dir
        os.makedirs(snapshot_dir, exist_ok=True)

        self._faces: dict[str, FaceRecord] = {}
        self._next_id = 1

        logger.info(
            f"FaceRecognizer 초기화 (임계값={similarity_threshold}, "
            f"임베딩 차원={self.embedder.embedding_dim})"
        )

    def process_frame(self, frame: np.ndarray, camera_id: str,
                      person_bboxes: list[tuple] | None = None,
                      ) -> list[dict]:
        """
        프레임에서 얼굴을 감지하고 식별.

        person_bboxes가 주어지면 해당 영역 내에서만 얼굴 탐색.

        Returns:
            list[dict]: 각 얼굴의 {face_id, bbox, confidence, sample_count, is_new}
        """
        now = time.time()
        results = []

        if person_bboxes:
            # 사람 바운딩 박스 내에서 얼굴 탐색
            for pb in person_bboxes:
                px1, py1, px2, py2 = [int(v) for v in pb]
                h, w = frame.shape[:2]
                px1, py1 = max(0, px1), max(0, py1)
                px2, py2 = min(w, px2), min(h, py2)

                if px2 <= px1 or py2 <= py1:
                    continue

                person_crop = frame[py1:py2, px1:px2]
                face_bboxes = self.face_detector.detect(person_crop)

                for (fx1, fy1, fx2, fy2) in face_bboxes:
                    # 원본 좌표계로 변환
                    abs_bbox = (px1 + fx1, py1 + fy1, px1 + fx2, py1 + fy2)
                    face_crop = person_crop[fy1:fy2, fx1:fx2]
                    result = self._identify_face(face_crop, abs_bbox, camera_id, now)
                    if result:
                        results.append(result)
        else:
            # 전체 프레임에서 얼굴 탐색
            face_bboxes = self.face_detector.detect(frame)
            for (fx1, fy1, fx2, fy2) in face_bboxes:
                face_crop = frame[fy1:fy2, fx1:fx2]
                result = self._identify_face(
                    face_crop, (fx1, fy1, fx2, fy2), camera_id, now,
                )
                if result:
                    results.append(result)

        return results

    def _identify_face(self, face_crop: np.ndarray,
                       bbox: tuple[int, int, int, int],
                       camera_id: str,
                       timestamp: float) -> dict | None:
        """단일 얼굴 식별 + 점진적 학습"""
        if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
            return None

        embedding = self.embedder.extract(face_crop)

        # 기존 얼굴 DB에서 매칭
        best_id = None
        best_sim = -1.0

        for fid, record in self._faces.items():
            sim = self._cosine_similarity(embedding, record.embedding)
            if sim > best_sim:
                best_sim = sim
                best_id = fid

        is_new = False

        if best_id is not None and best_sim >= self.similarity_threshold:
            # ── 기존 인물 매칭 성공 → 점진적 학습 ──
            record = self._faces[best_id]
            record.sample_count += 1

            # 이동 평균: 샘플이 많을수록 기존 임베딩 비중↑ → 안정화
            # alpha = 1 / (sample_count) → 초기엔 빠르게 수렴, 나중엔 안정
            alpha = max(1.0 / record.sample_count, 0.01)
            record.embedding = (1 - alpha) * record.embedding + alpha * embedding
            norm = np.linalg.norm(record.embedding)
            if norm > 0:
                record.embedding = record.embedding / norm

            record.last_seen = timestamp
            # 신뢰도: 샘플 수 기반 (많을수록 높아짐, 최대 0.99)
            record.confidence_score = min(
                0.99, 1.0 - (1.0 / (1.0 + record.sample_count * 0.1))
            )
            if camera_id not in record.camera_history:
                record.camera_history.append(camera_id)

            face_id = best_id
        else:
            # ── 새 인물 등록 ──
            is_new = True
            face_id = f"FACE_{self._next_id:06d}"
            self._next_id += 1

            record = FaceRecord(
                face_id=face_id,
                embedding=embedding.copy(),
                sample_count=1,
                first_seen=timestamp,
                last_seen=timestamp,
                confidence_score=0.1,
                camera_history=[camera_id],
            )
            self._faces[face_id] = record

            # 대표 스냅샷 저장
            self._save_snapshot(face_id, face_crop)

        return {
            "face_id": face_id,
            "bbox": bbox,
            "similarity": float(best_sim) if not is_new else 0.0,
            "confidence": record.confidence_score,
            "sample_count": record.sample_count,
            "is_new": is_new,
        }

    def _save_snapshot(self, face_id: str, face_crop: np.ndarray):
        """대표 얼굴 스냅샷 저장"""
        path = os.path.join(self.snapshot_dir, f"{face_id}.jpg")
        resized = cv2.resize(face_crop, (128, 128))
        cv2.imwrite(path, resized)
        self._faces[face_id].snapshot_path = path

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        dot = np.dot(a.flatten(), b.flatten())
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    # ── 조회 API ──

    def get_face(self, face_id: str) -> FaceRecord | None:
        return self._faces.get(face_id)

    def get_all_faces(self) -> dict[str, FaceRecord]:
        return dict(self._faces)

    def get_face_count(self) -> int:
        return len(self._faces)

    def get_recognition_stats(self) -> dict:
        """인식 시스템 통계"""
        if not self._faces:
            return {"total": 0, "avg_samples": 0, "avg_confidence": 0, "high_confidence": 0}
        counts = [f.sample_count for f in self._faces.values()]
        confs = [f.confidence_score for f in self._faces.values()]
        return {
            "total": len(self._faces),
            "avg_samples": round(sum(counts) / len(counts), 1),
            "avg_confidence": round(sum(confs) / len(confs), 3),
            "high_confidence": sum(1 for c in confs if c > 0.7),
        }

    # ── 영구 저장 / 로드 ──

    def export_db(self) -> dict:
        """전체 얼굴 DB를 직렬화"""
        data = {}
        for fid, rec in self._faces.items():
            data[fid] = {
                "face_id": rec.face_id,
                "embedding": rec.embedding.tolist(),
                "sample_count": rec.sample_count,
                "first_seen": rec.first_seen,
                "last_seen": rec.last_seen,
                "confidence_score": rec.confidence_score,
                "camera_history": rec.camera_history,
                "snapshot_path": rec.snapshot_path,
            }
        return data

    def import_db(self, data: dict):
        """과거 얼굴 DB 로드 (재시작 시 호출)"""
        for fid, info in data.items():
            self._faces[fid] = FaceRecord(
                face_id=info["face_id"],
                embedding=np.array(info["embedding"], dtype=np.float32),
                sample_count=info.get("sample_count", 1),
                first_seen=info.get("first_seen", 0),
                last_seen=info.get("last_seen", 0),
                confidence_score=info.get("confidence_score", 0.1),
                camera_history=info.get("camera_history", []),
                snapshot_path=info.get("snapshot_path"),
            )
            num = int(fid.split("_")[1])
            if num >= self._next_id:
                self._next_id = num + 1
        logger.info(f"얼굴 DB 로드: {len(data)}명")

    def save_to_file(self, path: str = "data/face_db.json"):
        """파일로 저장"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = self.export_db()
        with open(path, "w") as f:
            json.dump(data, f, ensure_ascii=False)
        logger.info(f"얼굴 DB 저장: {len(data)}명 → {path}")

    def load_from_file(self, path: str = "data/face_db.json"):
        """파일에서 로드"""
        if not os.path.exists(path):
            logger.info(f"얼굴 DB 파일 없음: {path}")
            return
        with open(path, "r") as f:
            data = json.load(f)
        self.import_db(data)
