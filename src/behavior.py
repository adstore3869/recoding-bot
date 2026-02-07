"""
행동 인식 모듈
- 존(zone) 기반 행동 분류: 결제, 관심, 체류, 입장/퇴장
- 체류 시간 추적
- 인물별 행동 이력 관리
"""

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.models import BehaviorType, BehaviorEvent

logger = logging.getLogger(__name__)


@dataclass
class ZoneDefinition:
    name: str
    polygon: np.ndarray          # shape: (N, 2)
    behavior_type: BehaviorType


@dataclass
class PersonState:
    """개별 인물의 현재 상태 추적"""
    person_id: str
    current_zone: str | None = None
    zone_enter_time: float = 0.0
    last_position: tuple[float, float] | None = None
    last_seen: float = 0.0
    positions: list = field(default_factory=list)   # 최근 위치 이력
    is_inside: bool = False
    total_dwell_time: float = 0.0


class BehaviorAnalyzer:
    """존 기반 행동 분석기"""

    def __init__(self, zone_definitions: dict[str, list[list[int]]],
                 dwell_time_threshold: float = 5.0,
                 interest_time_threshold: float = 3.0):
        self.zones: list[ZoneDefinition] = []
        self.dwell_time_threshold = dwell_time_threshold
        self.interest_time_threshold = interest_time_threshold

        # 존 이름 → 행동 타입 매핑
        zone_behavior_map = {
            "payment_zone": BehaviorType.PAYMENT,
            "interest_zone": BehaviorType.INTEREST,
            "entrance_zone": BehaviorType.ENTRANCE,
        }

        for zone_name, points in zone_definitions.items():
            polygon = np.array(points, dtype=np.int32)
            behavior = zone_behavior_map.get(zone_name, BehaviorType.DWELLING)
            self.zones.append(ZoneDefinition(
                name=zone_name,
                polygon=polygon,
                behavior_type=behavior,
            ))

        # 인물별 상태 추적
        self._person_states: dict[str, PersonState] = {}
        self._events: list[BehaviorEvent] = []

        logger.info(f"BehaviorAnalyzer 초기화 완료 ({len(self.zones)}개 존 정의됨)")

    def _get_center(self, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _point_in_zone(self, point: tuple[float, float],
                       zone: ZoneDefinition) -> bool:
        pt = np.array([[int(point[0]), int(point[1])]])
        result = cv2.pointPolygonTest(zone.polygon, (float(point[0]), float(point[1])), False)
        return result >= 0

    def _get_current_zone(self, point: tuple[float, float]) -> ZoneDefinition | None:
        for zone in self.zones:
            if self._point_in_zone(point, zone):
                return zone
        return None

    def _estimate_speed(self, state: PersonState) -> float:
        """최근 위치 기반 이동 속도 추정 (px/sec)"""
        if len(state.positions) < 2:
            return 0.0
        recent = state.positions[-5:]  # 최근 5개 위치
        total_dist = 0.0
        for i in range(1, len(recent)):
            p1 = recent[i - 1]
            p2 = recent[i]
            total_dist += np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
        time_span = state.last_seen - (state.last_seen - len(recent) * 0.033)
        if time_span <= 0:
            return 0.0
        return total_dist / max(time_span, 0.001)

    def analyze(self, person_id: str, camera_id: str,
                bbox: tuple[float, float, float, float],
                timestamp: float) -> list[BehaviorEvent]:
        """
        인물의 현재 위치를 분석하여 행동 이벤트 반환.
        프레임마다 호출됨.
        """
        center = self._get_center(bbox)
        events = []

        # 인물 상태 초기화 / 가져오기
        if person_id not in self._person_states:
            self._person_states[person_id] = PersonState(
                person_id=person_id,
                last_seen=timestamp,
            )

        state = self._person_states[person_id]
        state.positions.append(center)
        if len(state.positions) > 100:
            state.positions = state.positions[-100:]

        # 현재 존 판정
        current_zone = self._get_current_zone(center)
        current_zone_name = current_zone.name if current_zone else None

        # 입장 감지
        if not state.is_inside and current_zone and current_zone.behavior_type == BehaviorType.ENTRANCE:
            state.is_inside = True
            event = BehaviorEvent(
                person_id=person_id,
                camera_id=camera_id,
                behavior_type=BehaviorType.ENTRANCE,
                timestamp=timestamp,
                zone_name=current_zone_name,
                bbox=bbox,
            )
            events.append(event)
            logger.info(f"입장 감지: {person_id} (카메라: {camera_id})")

        # 존 전환 감지
        if current_zone_name != state.current_zone:
            # 이전 존 퇴장 → 체류 시간 기록
            if state.current_zone and state.zone_enter_time > 0:
                dwell_duration = timestamp - state.zone_enter_time
                state.total_dwell_time += dwell_duration

                if dwell_duration >= self.dwell_time_threshold:
                    event = BehaviorEvent(
                        person_id=person_id,
                        camera_id=camera_id,
                        behavior_type=BehaviorType.DWELLING,
                        timestamp=state.zone_enter_time,
                        zone_name=state.current_zone,
                        duration=dwell_duration,
                        bbox=bbox,
                        metadata={"action": "zone_dwell_complete"},
                    )
                    events.append(event)

            # 새 존 진입
            state.current_zone = current_zone_name
            state.zone_enter_time = timestamp

            if current_zone:
                if current_zone.behavior_type == BehaviorType.PAYMENT:
                    event = BehaviorEvent(
                        person_id=person_id,
                        camera_id=camera_id,
                        behavior_type=BehaviorType.PAYMENT,
                        timestamp=timestamp,
                        zone_name=current_zone_name,
                        bbox=bbox,
                        metadata={"action": "entered_payment_zone"},
                    )
                    events.append(event)
                    logger.info(f"결제 구역 진입: {person_id}")

                elif current_zone.behavior_type == BehaviorType.INTEREST:
                    event = BehaviorEvent(
                        person_id=person_id,
                        camera_id=camera_id,
                        behavior_type=BehaviorType.INTEREST,
                        timestamp=timestamp,
                        zone_name=current_zone_name,
                        bbox=bbox,
                        metadata={"action": "entered_interest_zone"},
                    )
                    events.append(event)
                    logger.info(f"관심 구역 진입: {person_id}")

        # 관심 구역 내 체류 시간 체크
        elif (current_zone and current_zone.behavior_type == BehaviorType.INTEREST
              and state.zone_enter_time > 0):
            dwell_in_zone = timestamp - state.zone_enter_time
            if dwell_in_zone >= self.interest_time_threshold:
                speed = self._estimate_speed(state)
                if speed < 50:  # 느린 이동 = 관심
                    event = BehaviorEvent(
                        person_id=person_id,
                        camera_id=camera_id,
                        behavior_type=BehaviorType.INTEREST,
                        timestamp=timestamp,
                        zone_name=current_zone_name,
                        duration=dwell_in_zone,
                        bbox=bbox,
                        metadata={"action": "showing_interest", "speed": speed},
                    )
                    events.append(event)

        # 이동 속도 기반 행동 분류
        speed = self._estimate_speed(state)
        if speed > 100 and current_zone is None:
            event = BehaviorEvent(
                person_id=person_id,
                camera_id=camera_id,
                behavior_type=BehaviorType.PASSING,
                timestamp=timestamp,
                bbox=bbox,
                metadata={"speed": speed},
            )
            events.append(event)
        elif speed < 30 and current_zone is None and state.is_inside:
            event = BehaviorEvent(
                person_id=person_id,
                camera_id=camera_id,
                behavior_type=BehaviorType.BROWSING,
                timestamp=timestamp,
                bbox=bbox,
                metadata={"speed": speed},
            )
            events.append(event)

        state.last_position = center
        state.last_seen = timestamp

        # 이벤트 기록
        self._events.extend(events)
        return events

    def get_person_state(self, person_id: str) -> PersonState | None:
        return self._person_states.get(person_id)

    def get_all_events(self) -> list[BehaviorEvent]:
        return list(self._events)

    def get_events_for_person(self, person_id: str) -> list[BehaviorEvent]:
        return [e for e in self._events if e.person_id == person_id]

    def get_zone_occupancy(self) -> dict[str, int]:
        """각 존의 현재 인원 수"""
        occupancy = {z.name: 0 for z in self.zones}
        now = time.time()
        for state in self._person_states.values():
            if state.current_zone and (now - state.last_seen) < 5.0:
                if state.current_zone in occupancy:
                    occupancy[state.current_zone] += 1
        return occupancy

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """프레임에 존 영역을 시각화"""
        overlay = frame.copy()
        colors = {
            BehaviorType.PAYMENT: (0, 0, 255),
            BehaviorType.INTEREST: (0, 255, 255),
            BehaviorType.ENTRANCE: (0, 255, 0),
            BehaviorType.DWELLING: (255, 255, 0),
        }
        for zone in self.zones:
            color = colors.get(zone.behavior_type, (128, 128, 128))
            cv2.fillPoly(overlay, [zone.polygon], color)
            # 존 이름 표시
            centroid = zone.polygon.mean(axis=0).astype(int)
            cv2.putText(overlay, zone.name, tuple(centroid),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
