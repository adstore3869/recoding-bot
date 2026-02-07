"""
데이터 저장 및 분석 모듈
- SQLAlchemy 기반 데이터베이스
- 인물 방문 기록, 행동 이벤트, 분석 결과 저장
- 과거 데이터 조회 및 통계 분석
"""

import json
import logging
import time
from datetime import datetime, timedelta

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime,
    create_engine, func, desc,
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session

logger = logging.getLogger(__name__)

Base = declarative_base()


class PersonRecord(Base):
    """인물 기록 테이블"""
    __tablename__ = "persons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    global_id = Column(String(50), unique=True, nullable=False, index=True)
    first_seen = Column(DateTime, nullable=False)
    last_seen = Column(DateTime, nullable=False)
    total_visits = Column(Integer, default=1)
    total_dwell_time = Column(Float, default=0.0)
    features_json = Column(Text)  # 직렬화된 특징 벡터
    camera_history = Column(Text)  # JSON: 방문한 카메라 목록


class BehaviorRecord(Base):
    """행동 이벤트 테이블"""
    __tablename__ = "behavior_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String(50), nullable=False, index=True)
    camera_id = Column(String(50), nullable=False)
    behavior_type = Column(String(30), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    zone_name = Column(String(50))
    duration = Column(Float, default=0.0)
    bbox_json = Column(Text)
    metadata_json = Column(Text)


class VisitSession(Base):
    """방문 세션 테이블 (입장~퇴장 단위)"""
    __tablename__ = "visit_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String(50), nullable=False, index=True)
    session_start = Column(DateTime, nullable=False)
    session_end = Column(DateTime)
    cameras_visited = Column(Text)  # JSON
    zones_visited = Column(Text)    # JSON
    total_dwell_time = Column(Float, default=0.0)
    behaviors_summary = Column(Text)  # JSON


class FaceDBRecord(Base):
    """얼굴 인식 기록 테이블"""
    __tablename__ = "face_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    face_id = Column(String(50), unique=True, nullable=False, index=True)
    sample_count = Column(Integer, default=1)
    confidence_score = Column(Float, default=0.0)
    first_seen = Column(DateTime, nullable=False)
    last_seen = Column(DateTime, nullable=False)
    camera_history = Column(Text)
    embedding_json = Column(Text)
    snapshot_path = Column(String(255))


class AIAnalysisRecord(Base):
    """AI 분석 결과 테이블"""
    __tablename__ = "ai_analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(String(50), nullable=False, index=True)
    provider = Column(String(30), nullable=False)
    timestamp = Column(DateTime, nullable=False, index=True)
    summary = Column(Text)
    person_count = Column(Integer, default=0)
    persons_json = Column(Text)
    scene_description = Column(Text)
    notable_events_json = Column(Text)


class TrackingDatabase:
    """트래킹 데이터베이스 관리"""

    def __init__(self, db_url: str = "sqlite:///data/tracking.db", echo: bool = False):
        self.engine = create_engine(db_url, echo=echo)
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine)
        logger.info(f"데이터베이스 초기화 완료: {db_url}")

    def _get_session(self) -> Session:
        return self._session_factory()

    # ── 인물 기록 ──

    def upsert_person(self, global_id: str, first_seen: float,
                      last_seen: float, total_visits: int,
                      features: list[float] | None = None,
                      camera_history: list[str] | None = None):
        session = self._get_session()
        try:
            record = session.query(PersonRecord).filter_by(global_id=global_id).first()
            if record:
                record.last_seen = datetime.fromtimestamp(last_seen)
                record.total_visits = total_visits
                if features:
                    record.features_json = json.dumps(features)
                if camera_history:
                    record.camera_history = json.dumps(camera_history)
            else:
                record = PersonRecord(
                    global_id=global_id,
                    first_seen=datetime.fromtimestamp(first_seen),
                    last_seen=datetime.fromtimestamp(last_seen),
                    total_visits=total_visits,
                    features_json=json.dumps(features) if features else None,
                    camera_history=json.dumps(camera_history) if camera_history else None,
                )
                session.add(record)
            session.commit()
        finally:
            session.close()

    def get_person(self, global_id: str) -> dict | None:
        session = self._get_session()
        try:
            record = session.query(PersonRecord).filter_by(global_id=global_id).first()
            if not record:
                return None
            return {
                "global_id": record.global_id,
                "first_seen": record.first_seen.isoformat(),
                "last_seen": record.last_seen.isoformat(),
                "total_visits": record.total_visits,
                "total_dwell_time": record.total_dwell_time,
                "camera_history": json.loads(record.camera_history) if record.camera_history else [],
            }
        finally:
            session.close()

    def get_all_person_features(self) -> dict[str, list[float]]:
        """모든 인물의 특징 벡터를 로드 (Re-ID용)"""
        session = self._get_session()
        try:
            records = session.query(PersonRecord).filter(
                PersonRecord.features_json.isnot(None)
            ).all()
            return {
                r.global_id: json.loads(r.features_json)
                for r in records
            }
        finally:
            session.close()

    # ── 행동 이벤트 ──

    def save_behavior_event(self, person_id: str, camera_id: str,
                            behavior_type: str, timestamp: float,
                            zone_name: str | None = None,
                            duration: float = 0.0,
                            bbox: tuple | None = None,
                            metadata: dict | None = None):
        session = self._get_session()
        try:
            record = BehaviorRecord(
                person_id=person_id,
                camera_id=camera_id,
                behavior_type=behavior_type,
                timestamp=datetime.fromtimestamp(timestamp),
                zone_name=zone_name,
                duration=duration,
                bbox_json=json.dumps(bbox) if bbox else None,
                metadata_json=json.dumps(metadata) if metadata else None,
            )
            session.add(record)
            session.commit()
        finally:
            session.close()

    def save_behavior_events_batch(self, events: list[dict]):
        """행동 이벤트 일괄 저장"""
        session = self._get_session()
        try:
            for e in events:
                record = BehaviorRecord(
                    person_id=e["person_id"],
                    camera_id=e["camera_id"],
                    behavior_type=e["behavior_type"],
                    timestamp=datetime.fromtimestamp(e["timestamp"]),
                    zone_name=e.get("zone_name"),
                    duration=e.get("duration", 0.0),
                    bbox_json=json.dumps(e.get("bbox")) if e.get("bbox") else None,
                    metadata_json=json.dumps(e.get("metadata")) if e.get("metadata") else None,
                )
                session.add(record)
            session.commit()
            logger.debug(f"행동 이벤트 {len(events)}건 저장 완료")
        finally:
            session.close()

    # ── 방문 세션 ──

    def create_visit_session(self, person_id: str, session_start: float) -> int:
        session = self._get_session()
        try:
            record = VisitSession(
                person_id=person_id,
                session_start=datetime.fromtimestamp(session_start),
            )
            session.add(record)
            session.commit()
            return record.id
        finally:
            session.close()

    def close_visit_session(self, session_id: int, session_end: float,
                            cameras: list[str], zones: list[str],
                            dwell_time: float, behaviors: dict):
        session = self._get_session()
        try:
            record = session.query(VisitSession).get(session_id)
            if record:
                record.session_end = datetime.fromtimestamp(session_end)
                record.cameras_visited = json.dumps(cameras)
                record.zones_visited = json.dumps(zones)
                record.total_dwell_time = dwell_time
                record.behaviors_summary = json.dumps(behaviors)
                session.commit()
        finally:
            session.close()

    # ── 분석 쿼리 ──

    def get_visit_count(self, days: int = 30) -> int:
        """최근 N일간 고유 방문자 수"""
        session = self._get_session()
        try:
            since = datetime.now() - timedelta(days=days)
            count = session.query(func.count(func.distinct(BehaviorRecord.person_id))).filter(
                BehaviorRecord.timestamp >= since
            ).scalar()
            return count or 0
        finally:
            session.close()

    def get_behavior_stats(self, days: int = 30) -> dict[str, int]:
        """최근 N일간 행동 유형별 건수"""
        session = self._get_session()
        try:
            since = datetime.now() - timedelta(days=days)
            results = session.query(
                BehaviorRecord.behavior_type,
                func.count(BehaviorRecord.id),
            ).filter(
                BehaviorRecord.timestamp >= since
            ).group_by(BehaviorRecord.behavior_type).all()
            return {r[0]: r[1] for r in results}
        finally:
            session.close()

    def get_peak_hours(self, days: int = 30) -> dict[int, int]:
        """최근 N일간 시간대별 방문 건수"""
        session = self._get_session()
        try:
            since = datetime.now() - timedelta(days=days)
            results = session.query(
                func.strftime("%H", BehaviorRecord.timestamp),
                func.count(func.distinct(BehaviorRecord.person_id)),
            ).filter(
                BehaviorRecord.timestamp >= since,
                BehaviorRecord.behavior_type == "entrance",
            ).group_by(
                func.strftime("%H", BehaviorRecord.timestamp)
            ).all()
            return {int(r[0]): r[1] for r in results}
        finally:
            session.close()

    def get_returning_visitors(self, days: int = 30) -> list[dict]:
        """재방문 고객 목록 (방문 횟수 2회 이상)"""
        session = self._get_session()
        try:
            since = datetime.now() - timedelta(days=days)
            results = session.query(
                PersonRecord.global_id,
                PersonRecord.total_visits,
                PersonRecord.first_seen,
                PersonRecord.last_seen,
            ).filter(
                PersonRecord.total_visits >= 2,
                PersonRecord.last_seen >= since,
            ).order_by(desc(PersonRecord.total_visits)).all()

            return [
                {
                    "global_id": r[0],
                    "total_visits": r[1],
                    "first_seen": r[2].isoformat(),
                    "last_seen": r[3].isoformat(),
                }
                for r in results
            ]
        finally:
            session.close()

    def get_zone_analytics(self, days: int = 30) -> dict[str, dict]:
        """존별 분석 (평균 체류 시간, 방문 횟수 등)"""
        session = self._get_session()
        try:
            since = datetime.now() - timedelta(days=days)
            results = session.query(
                BehaviorRecord.zone_name,
                func.count(BehaviorRecord.id),
                func.avg(BehaviorRecord.duration),
                func.count(func.distinct(BehaviorRecord.person_id)),
            ).filter(
                BehaviorRecord.timestamp >= since,
                BehaviorRecord.zone_name.isnot(None),
            ).group_by(BehaviorRecord.zone_name).all()

            return {
                r[0]: {
                    "event_count": r[1],
                    "avg_duration": round(r[2] or 0, 2),
                    "unique_visitors": r[3],
                }
                for r in results
            }
        finally:
            session.close()

    def get_person_journey(self, global_id: str) -> list[dict]:
        """특정 인물의 전체 행동 여정"""
        session = self._get_session()
        try:
            results = session.query(BehaviorRecord).filter_by(
                person_id=global_id
            ).order_by(BehaviorRecord.timestamp).all()

            return [
                {
                    "behavior_type": r.behavior_type,
                    "camera_id": r.camera_id,
                    "timestamp": r.timestamp.isoformat(),
                    "zone_name": r.zone_name,
                    "duration": r.duration,
                    "metadata": json.loads(r.metadata_json) if r.metadata_json else {},
                }
                for r in results
            ]
        finally:
            session.close()

    # ── 얼굴 인식 기록 ──

    def upsert_face(self, face_id: str, sample_count: int,
                    confidence_score: float, first_seen: float,
                    last_seen: float, camera_history: list[str] | None = None,
                    embedding: list[float] | None = None,
                    snapshot_path: str | None = None):
        session = self._get_session()
        try:
            record = session.query(FaceDBRecord).filter_by(face_id=face_id).first()
            if record:
                record.sample_count = sample_count
                record.confidence_score = confidence_score
                record.last_seen = datetime.fromtimestamp(last_seen)
                if camera_history:
                    record.camera_history = json.dumps(camera_history)
                if embedding:
                    record.embedding_json = json.dumps(embedding)
                if snapshot_path:
                    record.snapshot_path = snapshot_path
            else:
                record = FaceDBRecord(
                    face_id=face_id,
                    sample_count=sample_count,
                    confidence_score=confidence_score,
                    first_seen=datetime.fromtimestamp(first_seen),
                    last_seen=datetime.fromtimestamp(last_seen),
                    camera_history=json.dumps(camera_history) if camera_history else None,
                    embedding_json=json.dumps(embedding) if embedding else None,
                    snapshot_path=snapshot_path,
                )
                session.add(record)
            session.commit()
        finally:
            session.close()

    def get_face(self, face_id: str) -> dict | None:
        session = self._get_session()
        try:
            r = session.query(FaceDBRecord).filter_by(face_id=face_id).first()
            if not r:
                return None
            return {
                "face_id": r.face_id,
                "sample_count": r.sample_count,
                "confidence_score": r.confidence_score,
                "first_seen": r.first_seen.isoformat(),
                "last_seen": r.last_seen.isoformat(),
                "camera_history": json.loads(r.camera_history) if r.camera_history else [],
                "snapshot_path": r.snapshot_path,
            }
        finally:
            session.close()

    def get_all_faces(self, limit: int = 100) -> list[dict]:
        session = self._get_session()
        try:
            records = session.query(FaceDBRecord).order_by(
                desc(FaceDBRecord.last_seen)
            ).limit(limit).all()
            return [
                {
                    "face_id": r.face_id,
                    "sample_count": r.sample_count,
                    "confidence_score": round(r.confidence_score, 3),
                    "first_seen": r.first_seen.isoformat(),
                    "last_seen": r.last_seen.isoformat(),
                    "camera_history": json.loads(r.camera_history) if r.camera_history else [],
                    "snapshot_path": r.snapshot_path,
                }
                for r in records
            ]
        finally:
            session.close()

    def get_all_face_embeddings(self) -> dict[str, dict]:
        """모든 얼굴 임베딩 로드 (재시작 시 FaceRecognizer에 주입)"""
        session = self._get_session()
        try:
            records = session.query(FaceDBRecord).filter(
                FaceDBRecord.embedding_json.isnot(None)
            ).all()
            result = {}
            for r in records:
                result[r.face_id] = {
                    "face_id": r.face_id,
                    "embedding": json.loads(r.embedding_json),
                    "sample_count": r.sample_count,
                    "first_seen": r.first_seen.timestamp(),
                    "last_seen": r.last_seen.timestamp(),
                    "confidence_score": r.confidence_score,
                    "camera_history": json.loads(r.camera_history) if r.camera_history else [],
                    "snapshot_path": r.snapshot_path,
                }
            return result
        finally:
            session.close()

    # ── AI 분석 결과 ──

    def save_ai_analysis(self, camera_id: str, provider: str,
                         timestamp: float, summary: str,
                         person_count: int = 0,
                         persons: list[dict] | None = None,
                         scene_description: str = "",
                         notable_events: list[str] | None = None):
        session = self._get_session()
        try:
            record = AIAnalysisRecord(
                camera_id=camera_id,
                provider=provider,
                timestamp=datetime.fromtimestamp(timestamp),
                summary=summary,
                person_count=person_count,
                persons_json=json.dumps(persons, ensure_ascii=False) if persons else None,
                scene_description=scene_description,
                notable_events_json=json.dumps(notable_events, ensure_ascii=False) if notable_events else None,
            )
            session.add(record)
            session.commit()
        finally:
            session.close()

    def get_ai_analyses(self, camera_id: str | None = None,
                        limit: int = 20) -> list[dict]:
        session = self._get_session()
        try:
            q = session.query(AIAnalysisRecord)
            if camera_id:
                q = q.filter_by(camera_id=camera_id)
            records = q.order_by(desc(AIAnalysisRecord.timestamp)).limit(limit).all()
            return [
                {
                    "camera_id": r.camera_id,
                    "provider": r.provider,
                    "timestamp": r.timestamp.isoformat(),
                    "summary": r.summary,
                    "person_count": r.person_count,
                    "persons": json.loads(r.persons_json) if r.persons_json else [],
                    "scene_description": r.scene_description,
                    "notable_events": json.loads(r.notable_events_json) if r.notable_events_json else [],
                }
                for r in records
            ]
        finally:
            session.close()
