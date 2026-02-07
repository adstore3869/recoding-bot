"""
Multi-Camera Tracking Bot - 메인 애플리케이션
==============================================
실시간으로 여러 카메라에서 사람들을 감지, 추적, 재식별하고
행동 데이터를 수집/분석하는 통합 시스템.

사용법:
    python main.py                      # 기본 설정으로 실행
    python main.py --config config.yaml # 설정 파일 지정
    python main.py --no-display         # 화면 표시 없이 실행
    python main.py --dashboard-only     # 대시보드만 실행
"""

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.camera_manager import MultiCameraManager, CameraConfig
from src.detector import PersonDetector
from src.tracker import MultiObjectTracker
from src.reid import PersonReIdentifier
from src.behavior import BehaviorAnalyzer
from src.face_recognition import FaceRecognizer
from src.ai_analyzer import AIAnalyzer
from src.database import TrackingDatabase
from src.dashboard import app as dashboard_app, init_dashboard

logger = logging.getLogger(__name__)


class TrackingBot:
    """멀티 카메라 트래킹 봇 메인 클래스"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self._setup_logging()
        self._running = False

        # 데이터 디렉토리 생성
        os.makedirs("data", exist_ok=True)
        os.makedirs("logs", exist_ok=True)

        # 모듈 초기화
        logger.info("=== Multi-Camera Tracking Bot 초기화 시작 ===")

        # 1. 데이터베이스
        self.db = TrackingDatabase(
            db_url=self.config["database"]["url"],
            echo=self.config["database"].get("echo", False),
        )

        # 2. 카메라 매니저
        self.camera_manager = MultiCameraManager()

        # 3. 사람 감지기
        det_cfg = self.config["detection"]
        self.detector = PersonDetector(
            model_path=det_cfg["model"],
            confidence_threshold=det_cfg["confidence_threshold"],
            person_class_id=det_cfg["person_class_id"],
            device=det_cfg.get("device", "auto"),
        )

        # 4. 카메라별 트래커
        trk_cfg = self.config["tracking"]
        self.trackers: dict[str, MultiObjectTracker] = {}

        # 5. 인물 재식별기
        reid_cfg = self.config["reid"]
        self.reid = PersonReIdentifier(
            distance_threshold=reid_cfg["distance_threshold"],
            device=det_cfg.get("device", "auto"),
        )

        # 과거 Re-ID 데이터 로드
        self._load_reid_history()

        # 6. 행동 분석기
        beh_cfg = self.config["behavior"]
        self.behavior = BehaviorAnalyzer(
            zone_definitions=beh_cfg["zone_definitions"],
            dwell_time_threshold=beh_cfg["dwell_time_threshold"],
            interest_time_threshold=beh_cfg["interest_time_threshold"],
        )

        # 7. 얼굴 인식기 (점진적 학습)
        face_cfg = self.config.get("face_recognition", {})
        self.face_recognizer = FaceRecognizer(
            similarity_threshold=face_cfg.get("similarity_threshold", 0.55),
            min_face_size=face_cfg.get("min_face_size", 40),
            snapshot_dir=face_cfg.get("snapshot_dir", "data/faces"),
        )
        self._load_face_db()

        # 8. AI 분석기 (외부 API)
        ai_cfg = self.config.get("ai_analysis", {})
        self.ai_analyzer = AIAnalyzer(
            provider=ai_cfg.get("provider", "anthropic"),
            api_key=ai_cfg.get("api_key"),
            model=ai_cfg.get("model"),
            analysis_interval=ai_cfg.get("interval", 10.0),
            max_image_size=ai_cfg.get("max_image_size", 1024),
        )

        # 대시보드 초기화
        init_dashboard(
            self.db, self.reid, self.behavior, self.camera_manager,
            self.face_recognizer, self.ai_analyzer,
        )

        # 이벤트 버퍼 (DB 일괄 저장용)
        self._event_buffer: list[dict] = []
        self._buffer_flush_interval = 5.0  # 초
        self._last_flush_time = time.time()

        # Re-ID 특징 저장 간격
        self._reid_save_interval = 60.0  # 초
        self._last_reid_save = time.time()

        # 얼굴 DB 저장 간격
        self._face_save_interval = 30.0  # 초
        self._last_face_save = time.time()

        logger.info("=== 초기화 완료 ===")

    def _load_config(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _setup_logging(self):
        log_cfg = self.config.get("logging", {})
        log_level = getattr(logging, log_cfg.get("level", "INFO"))
        log_file = log_cfg.get("file", "logs/tracker.log")

        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        logging.basicConfig(
            level=log_level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_file, encoding="utf-8"),
            ],
        )

    def _load_face_db(self):
        """과거 얼굴 DB 로드"""
        face_cfg = self.config.get("face_recognition", {})
        db_path = face_cfg.get("db_path", "data/face_db.json")
        self.face_recognizer.load_from_file(db_path)

        # DB에서도 로드
        db_faces = self.db.get_all_face_embeddings()
        if db_faces:
            self.face_recognizer.import_db(db_faces)
            logger.info(f"DB에서 {len(db_faces)}명의 얼굴 데이터 로드")

    def _save_face_db(self):
        """얼굴 DB 저장"""
        face_cfg = self.config.get("face_recognition", {})
        db_path = face_cfg.get("db_path", "data/face_db.json")
        self.face_recognizer.save_to_file(db_path)

        # DB에도 저장
        for fid, rec in self.face_recognizer.get_all_faces().items():
            self.db.upsert_face(
                face_id=fid,
                sample_count=rec.sample_count,
                confidence_score=rec.confidence_score,
                first_seen=rec.first_seen,
                last_seen=rec.last_seen,
                camera_history=rec.camera_history,
                embedding=rec.embedding.tolist(),
                snapshot_path=rec.snapshot_path,
            )

    def _load_reid_history(self):
        """과거 촬영 기록에서 인물 특징 데이터 로드"""
        features_path = self.config["reid"].get("feature_db_path", "data/reid_features.db")
        if os.path.exists(features_path):
            try:
                with open(features_path, "r") as f:
                    data = json.load(f)
                self.reid.import_features(data)
                logger.info(f"과거 인물 데이터 로드 완료: {features_path}")
            except Exception as e:
                logger.warning(f"과거 인물 데이터 로드 실패: {e}")

        # DB에서도 특징 벡터 로드
        db_features = self.db.get_all_person_features()
        if db_features:
            import_data = {}
            for gid, feat_list in db_features.items():
                import_data[gid] = {
                    "global_id": gid,
                    "features": feat_list,
                    "first_seen": time.time(),
                    "last_seen": time.time(),
                    "total_visits": 1,
                    "camera_history": [],
                }
            self.reid.import_features(import_data)
            logger.info(f"DB에서 {len(db_features)}건의 인물 특징 로드")

    def _save_reid_features(self):
        """인물 특징 데이터를 파일로 저장"""
        features_path = self.config["reid"].get("feature_db_path", "data/reid_features.db")
        os.makedirs(os.path.dirname(features_path), exist_ok=True)
        data = self.reid.export_features()
        with open(features_path, "w") as f:
            json.dump(data, f)
        logger.debug(f"인물 특징 데이터 저장: {len(data)}건")

    def _flush_event_buffer(self):
        """이벤트 버퍼를 DB에 일괄 저장"""
        if not self._event_buffer:
            return
        self.db.save_behavior_events_batch(self._event_buffer)
        self._event_buffer.clear()

    def start_cameras(self):
        """설정 파일의 카메라들을 시작"""
        for cam_cfg in self.config["cameras"]:
            config = CameraConfig(
                id=cam_cfg["id"],
                name=cam_cfg["name"],
                source=cam_cfg["source"],
                fps=cam_cfg.get("fps", 30),
                resolution=tuple(cam_cfg.get("resolution", [1920, 1080])),
            )
            if self.camera_manager.add_camera(config):
                trk_cfg = self.config["tracking"]
                self.trackers[config.id] = MultiObjectTracker(
                    max_age=trk_cfg["max_age"],
                    min_hits=trk_cfg["min_hits"],
                    iou_threshold=trk_cfg["iou_threshold"],
                )
                logger.info(f"카메라 '{config.name}' 추가 완료")
            else:
                logger.error(f"카메라 '{config.name}' 추가 실패")

    def process_frame(self, camera_id: str, frame: np.ndarray,
                      timestamp: float) -> np.ndarray:
        """
        단일 프레임 처리 파이프라인:
        감지 → 추적 → 재식별 → 얼굴인식 → 행동분석 → AI분석 → 시각화
        """
        # 1. 사람 감지
        detections = self.detector.detect(frame)

        # 2. 다중 객체 추적
        tracker = self.trackers.get(camera_id)
        if not tracker:
            return frame

        tracks = tracker.update(detections)

        if not tracks:
            # 트랙이 없어도 AI 분석은 수행
            self.ai_analyzer.analyze_frame_async(frame, camera_id)
            return frame

        # 3. 인물 재식별 (Re-ID: 전신 기반)
        bboxes = [t.bbox for t in tracks]
        features = self.reid.extract_features(frame, bboxes)
        global_ids = self.reid.identify(features, camera_id)

        # 4. 얼굴 인식 (점진적 학습)
        face_results = self.face_recognizer.process_frame(
            frame, camera_id, person_bboxes=bboxes,
        )
        detected_face_ids = [f["face_id"] for f in face_results]

        # 5. 행동 분석 + 이벤트 수집
        for track, global_id in zip(tracks, global_ids):
            events = self.behavior.analyze(
                person_id=global_id,
                camera_id=camera_id,
                bbox=track.bbox,
                timestamp=timestamp,
            )

            for event in events:
                self._event_buffer.append({
                    "person_id": event.person_id,
                    "camera_id": event.camera_id,
                    "behavior_type": event.behavior_type.value,
                    "timestamp": event.timestamp,
                    "zone_name": event.zone_name,
                    "duration": event.duration,
                    "bbox": event.bbox,
                    "metadata": event.metadata,
                })

        # 6. AI 분석 (비동기, 주기적)
        ai_result = self.ai_analyzer.analyze_frame_async(
            frame, camera_id, face_ids=detected_face_ids,
        )

        # 7. 시각화
        annotated = self._draw_annotations(
            frame, tracks, global_ids, face_results,
        )
        return annotated

    def _draw_annotations(self, frame: np.ndarray,
                          tracks: list, global_ids: list[str],
                          face_results: list[dict] | None = None,
                          ) -> np.ndarray:
        """프레임에 트래킹 + 얼굴인식 결과 시각화"""
        # 존 영역 표시
        annotated = self.behavior.draw_zones(frame)

        for track, gid in zip(tracks, global_ids):
            x1, y1, x2, y2 = [int(v) for v in track.bbox]
            color = (0, 255, 0)

            # 바운딩 박스
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # 인물 ID 표시
            person = self.reid.get_person(gid)
            visits = person.total_visits if person else 1
            label = f"{gid} (V:{visits})"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # 행동 상태 표시
            state = self.behavior.get_person_state(gid)
            if state and state.current_zone:
                zone_label = f"Zone: {state.current_zone}"
                cv2.putText(annotated, zone_label, (x1, y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # 얼굴 인식 결과 표시
        if face_results:
            for fr in face_results:
                fx1, fy1, fx2, fy2 = fr["bbox"]
                conf = fr["confidence"]
                samples = fr["sample_count"]
                fid = fr["face_id"]

                # 신뢰도에 따른 색상 (낮음=빨강 → 높음=초록)
                g = int(min(255, conf * 255))
                r = int(min(255, (1 - conf) * 255))
                face_color = (0, g, r)

                cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), face_color, 2)
                face_label = f"{fid} S:{samples} C:{conf:.0%}"
                cv2.putText(annotated, face_label, (fx1, fy1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, face_color, 1)

        # 통계 오버레이
        face_stats = self.face_recognizer.get_recognition_stats()
        stats_text = (
            f"Tracks: {len(tracks)} | "
            f"Faces: {face_stats['total']} (Hi-Conf: {face_stats['high_confidence']})"
        )
        cv2.putText(annotated, stats_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return annotated

    def _periodic_tasks(self):
        """주기적 작업: 이벤트 버퍼 플러시, Re-ID 저장, 얼굴 DB 저장, AI 결과 저장"""
        now = time.time()

        # 이벤트 버퍼 플러시
        if now - self._last_flush_time >= self._buffer_flush_interval:
            self._flush_event_buffer()

            # AI 분석 결과도 DB에 저장
            for r in self.ai_analyzer.get_recent_results(limit=5):
                self.db.save_ai_analysis(
                    camera_id=r["camera_id"],
                    provider=r["provider"],
                    timestamp=r["timestamp"],
                    summary=r["summary"],
                    person_count=r["person_count"],
                    persons=r["persons"],
                    scene_description=r["scene_description"],
                    notable_events=r["notable_events"],
                )
            self._last_flush_time = now

        # Re-ID 특징 저장
        if now - self._last_reid_save >= self._reid_save_interval:
            self._save_reid_features()
            for gid, person in self.reid.get_all_persons().items():
                self.db.upsert_person(
                    global_id=gid,
                    first_seen=person.first_seen,
                    last_seen=person.last_seen,
                    total_visits=person.total_visits,
                    features=person.features.tolist(),
                    camera_history=person.camera_history,
                )
            self._last_reid_save = now

        # 얼굴 DB 저장
        if now - self._last_face_save >= self._face_save_interval:
            self._save_face_db()
            self._last_face_save = now

    def run(self, display: bool = True):
        """메인 루프 실행"""
        self._running = True
        self.start_cameras()

        if self.camera_manager.camera_count == 0:
            logger.error("활성 카메라 없음. 종료합니다.")
            return

        logger.info(f"트래킹 시작 ({self.camera_manager.camera_count}대 카메라)")

        try:
            while self._running:
                frames = self.camera_manager.get_all_frames()

                for camera_id, frame_data in frames.items():
                    if frame_data is None:
                        continue

                    annotated = self.process_frame(
                        camera_id=camera_id,
                        frame=frame_data.frame,
                        timestamp=frame_data.timestamp,
                    )

                    if display:
                        window_name = f"Camera: {camera_id}"
                        cv2.imshow(window_name, annotated)

                # 주기적 작업
                self._periodic_tasks()

                if display:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        logger.info("사용자 종료 요청 (q)")
                        break

                time.sleep(0.01)

        except KeyboardInterrupt:
            logger.info("키보드 인터럽트로 종료")
        finally:
            self.shutdown()

    def shutdown(self):
        """정상 종료"""
        logger.info("시스템 종료 중...")
        self._running = False

        # 남은 이벤트 저장
        self._flush_event_buffer()

        # Re-ID 데이터 저장
        self._save_reid_features()

        # 인물 정보 최종 저장
        for gid, person in self.reid.get_all_persons().items():
            self.db.upsert_person(
                global_id=gid,
                first_seen=person.first_seen,
                last_seen=person.last_seen,
                total_visits=person.total_visits,
                features=person.features.tolist(),
                camera_history=person.camera_history,
            )

        # 얼굴 DB 최종 저장
        self._save_face_db()

        # 카메라 중지
        self.camera_manager.stop_all()
        cv2.destroyAllWindows()
        logger.info("시스템 종료 완료")


def start_dashboard_server(host: str, port: int):
    """대시보드 서버를 별도 스레드에서 실행"""
    import uvicorn
    uvicorn.run(dashboard_app, host=host, port=port, log_level="warning")


def main():
    parser = argparse.ArgumentParser(description="Multi-Camera Tracking Bot")
    parser.add_argument("--config", default="config.yaml", help="설정 파일 경로")
    parser.add_argument("--no-display", action="store_true", help="화면 표시 없이 실행")
    parser.add_argument("--dashboard-only", action="store_true", help="대시보드만 실행")
    args = parser.parse_args()

    bot = TrackingBot(config_path=args.config)

    # SIGINT/SIGTERM 핸들러
    def signal_handler(sig, frame):
        bot.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 대시보드 서버 시작
    dash_cfg = bot.config.get("dashboard", {})
    dash_host = dash_cfg.get("host", "0.0.0.0")
    dash_port = dash_cfg.get("port", 8000)

    if args.dashboard_only:
        import uvicorn
        logger.info(f"대시보드만 실행: http://{dash_host}:{dash_port}")
        uvicorn.run(dashboard_app, host=dash_host, port=dash_port)
        return

    # 대시보드를 백그라운드 스레드에서 실행
    dash_thread = threading.Thread(
        target=start_dashboard_server,
        args=(dash_host, dash_port),
        daemon=True,
    )
    dash_thread.start()
    logger.info(f"대시보드 서버 시작: http://{dash_host}:{dash_port}")

    # 메인 트래킹 루프 실행
    bot.run(display=not args.no_display)


if __name__ == "__main__":
    main()
