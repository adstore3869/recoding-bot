"""
사람 감지 모듈
- YOLOv8 기반 실시간 사람 감지
- 바운딩 박스 + 신뢰도 반환
"""

import logging

import numpy as np
import torch
from ultralytics import YOLO

from src.models import Detection

logger = logging.getLogger(__name__)


class PersonDetector:
    """YOLOv8 기반 사람 감지기"""

    def __init__(self, model_path: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5,
                 person_class_id: int = 0,
                 device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.confidence_threshold = confidence_threshold
        self.person_class_id = person_class_id
        logger.info(f"PersonDetector 초기화 완료 (모델: {model_path}, 장치: {self.device})")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model(frame, verbose=False, device=self.device)

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())

                if cls_id != self.person_class_id:
                    continue
                if conf < self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                ))

        return detections

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        """여러 프레임을 배치로 감지 (GPU 효율 향상)"""
        all_results = self.model(frames, verbose=False, device=self.device)

        batch_detections = []
        for result in all_results:
            detections = []
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    conf = float(boxes.conf[i].item())

                    if cls_id != self.person_class_id:
                        continue
                    if conf < self.confidence_threshold:
                        continue

                    x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                    detections.append(Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=conf,
                        class_id=cls_id,
                    ))
            batch_detections.append(detections)

        return batch_detections
