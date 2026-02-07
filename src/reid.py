"""
Person Re-Identification (인물 재식별) 모듈
- 외형 특징 벡터 추출
- 과거 기록과 비교하여 동일 인물 식별
- 카메라 간 인물 매칭
"""

import logging
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from src.models import PersonIdentity

logger = logging.getLogger(__name__)


class SimpleReIDModel(nn.Module):
    """경량 Re-ID 특징 추출 모델 (ResNet18 기반)"""

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        import torchvision.models as models
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, feature_dim)
        self.bn = nn.BatchNorm1d(feature_dim)

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.bn(x)
        x = nn.functional.normalize(x, p=2, dim=1)
        return x


class PersonReIdentifier:
    """인물 재식별 시스템"""

    def __init__(self, distance_threshold: float = 0.4,
                 feature_dim: int = 512, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = SimpleReIDModel(feature_dim=feature_dim)
        self.model.to(self.device)
        self.model.eval()

        self.distance_threshold = distance_threshold
        self.feature_dim = feature_dim

        # 알려진 인물 데이터베이스 (메모리)
        self._known_persons: dict[str, PersonIdentity] = {}
        self._next_global_id = 1

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        logger.info(f"PersonReIdentifier 초기화 완료 (장치: {self.device})")

    def extract_features(self, frame: np.ndarray,
                         bboxes: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
        """프레임에서 각 바운딩 박스 영역의 특징 벡터 추출"""
        if not bboxes:
            return []

        h, w = frame.shape[:2]
        crops = []
        for bbox in bboxes:
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(w, int(bbox[2]))
            y2 = min(h, int(bbox[3]))

            if x2 <= x1 or y2 <= y1:
                # 유효하지 않은 bbox → 빈 특징
                crops.append(torch.zeros(3, 256, 128))
                continue

            crop = frame[y1:y2, x1:x2]
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(self.transform(crop))

        batch = torch.stack(crops).to(self.device)

        with torch.no_grad():
            features = self.model(batch)

        return [f.cpu().numpy() for f in features]

    def _cosine_distance(self, feat_a: np.ndarray, feat_b: np.ndarray) -> float:
        """코사인 거리 계산 (0=동일, 2=반대)"""
        dot = np.dot(feat_a.flatten(), feat_b.flatten())
        norm_a = np.linalg.norm(feat_a)
        norm_b = np.linalg.norm(feat_b)
        if norm_a == 0 or norm_b == 0:
            return 2.0
        similarity = dot / (norm_a * norm_b)
        return 1.0 - similarity

    def identify(self, features: list[np.ndarray],
                 camera_id: str) -> list[str]:
        """
        특징 벡터 리스트를 받아 각각의 전역 ID 반환.
        과거 기록에서 동일 인물이 있으면 해당 ID를, 없으면 새 ID 생성.
        """
        now = time.time()
        global_ids = []

        for feat in features:
            best_match_id = None
            best_distance = float("inf")

            # 기존 알려진 인물과 비교
            for gid, person in self._known_persons.items():
                dist = self._cosine_distance(feat, person.features)
                if dist < best_distance:
                    best_distance = dist
                    best_match_id = gid

            if best_match_id is not None and best_distance < self.distance_threshold:
                # 동일 인물 매칭 → 정보 업데이트
                person = self._known_persons[best_match_id]
                # 특징 벡터를 이동 평균으로 업데이트
                alpha = 0.3
                person.features = alpha * feat + (1 - alpha) * person.features
                person.features /= np.linalg.norm(person.features) + 1e-8
                person.last_seen = now
                person.total_visits += 1
                if camera_id not in person.camera_history:
                    person.camera_history.append(camera_id)
                global_ids.append(best_match_id)
                logger.debug(f"인물 재식별: {best_match_id} (거리: {best_distance:.3f})")
            else:
                # 새 인물 등록
                new_id = f"PERSON_{self._next_global_id:06d}"
                self._next_global_id += 1
                self._known_persons[new_id] = PersonIdentity(
                    global_id=new_id,
                    features=feat.copy(),
                    first_seen=now,
                    last_seen=now,
                    total_visits=1,
                    camera_history=[camera_id],
                )
                global_ids.append(new_id)
                logger.debug(f"새 인물 등록: {new_id}")

        return global_ids

    def get_person(self, global_id: str) -> PersonIdentity | None:
        return self._known_persons.get(global_id)

    def get_all_persons(self) -> dict[str, PersonIdentity]:
        return dict(self._known_persons)

    def get_person_count(self) -> int:
        return len(self._known_persons)

    def export_features(self) -> dict[str, dict]:
        """특징 DB를 직렬화 가능한 형태로 내보내기"""
        data = {}
        for gid, person in self._known_persons.items():
            data[gid] = {
                "global_id": person.global_id,
                "features": person.features.tolist(),
                "first_seen": person.first_seen,
                "last_seen": person.last_seen,
                "total_visits": person.total_visits,
                "camera_history": person.camera_history,
            }
        return data

    def import_features(self, data: dict[str, dict]):
        """직렬화된 특징 DB를 불러오기 (과거 기록 참조)"""
        for gid, info in data.items():
            self._known_persons[gid] = PersonIdentity(
                global_id=info["global_id"],
                features=np.array(info["features"], dtype=np.float32),
                first_seen=info["first_seen"],
                last_seen=info["last_seen"],
                total_visits=info.get("total_visits", 1),
                camera_history=info.get("camera_history", []),
            )
            # global ID 카운터 갱신
            num = int(gid.split("_")[1])
            if num >= self._next_global_id:
                self._next_global_id = num + 1
        logger.info(f"과거 인물 데이터 {len(data)}건 로드 완료")
