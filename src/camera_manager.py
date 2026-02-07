"""
멀티 카메라 매니저
- 여러 카메라 소스를 동시에 관리
- 각 카메라별 독립 스레드로 프레임 캡처
"""

import threading
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    id: str
    name: str
    source: int | str  # 0=웹캠, rtsp:// URL, 파일 경로
    fps: int = 30
    resolution: tuple[int, int] = (1920, 1080)


@dataclass
class FrameData:
    camera_id: str
    frame: np.ndarray
    timestamp: float
    frame_number: int


class CameraStream:
    """단일 카메라 스트림을 스레드로 관리"""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[FrameData] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_count = 0

    def start(self) -> bool:
        self.cap = cv2.VideoCapture(self.config.source)
        if not self.cap.isOpened():
            logger.error(f"카메라 '{self.config.name}' ({self.config.source}) 열기 실패")
            return False

        w, h = self.config.resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"카메라 '{self.config.name}' 시작됨 (소스: {self.config.source})")
        return True

    def _capture_loop(self):
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                # 영상 파일이면 처음부터 다시 재생
                if isinstance(self.config.source, str) and not self.config.source.startswith("rtsp"):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.warning(f"카메라 '{self.config.name}' 프레임 읽기 실패")
                time.sleep(0.1)
                continue

            self._frame_count += 1
            frame_data = FrameData(
                camera_id=self.config.id,
                frame=frame,
                timestamp=time.time(),
                frame_number=self._frame_count,
            )
            with self._lock:
                self._frame = frame_data

            # FPS 제한
            time.sleep(1.0 / self.config.fps)

    def read(self) -> Optional[FrameData]:
        with self._lock:
            return self._frame

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self.cap:
            self.cap.release()
        logger.info(f"카메라 '{self.config.name}' 중지됨")

    @property
    def is_running(self) -> bool:
        return self._running


class MultiCameraManager:
    """여러 카메라를 통합 관리"""

    def __init__(self):
        self._cameras: dict[str, CameraStream] = {}
        self._lock = threading.Lock()

    def add_camera(self, config: CameraConfig) -> bool:
        stream = CameraStream(config)
        if stream.start():
            with self._lock:
                self._cameras[config.id] = stream
            return True
        return False

    def remove_camera(self, camera_id: str):
        with self._lock:
            if camera_id in self._cameras:
                self._cameras[camera_id].stop()
                del self._cameras[camera_id]

    def get_frame(self, camera_id: str) -> Optional[FrameData]:
        with self._lock:
            stream = self._cameras.get(camera_id)
        if stream:
            return stream.read()
        return None

    def get_all_frames(self) -> dict[str, Optional[FrameData]]:
        with self._lock:
            camera_ids = list(self._cameras.keys())
        return {cid: self.get_frame(cid) for cid in camera_ids}

    def get_camera_ids(self) -> list[str]:
        with self._lock:
            return list(self._cameras.keys())

    def stop_all(self):
        with self._lock:
            for stream in self._cameras.values():
                stream.stop()
            self._cameras.clear()
        logger.info("모든 카메라 중지됨")

    @property
    def camera_count(self) -> int:
        with self._lock:
            return len(self._cameras)
