"""
공통 데이터 모델 (외부 의존성 없음)
"""

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int


class BehaviorType(str, Enum):
    ENTRANCE = "entrance"
    EXIT = "exit"
    PAYMENT = "payment"
    INTEREST = "interest"
    DWELLING = "dwelling"
    PASSING = "passing"
    BROWSING = "browsing"


@dataclass
class BehaviorEvent:
    person_id: str
    camera_id: str
    behavior_type: BehaviorType
    timestamp: float
    zone_name: str | None = None
    duration: float = 0.0
    bbox: tuple[float, float, float, float] | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class PersonIdentity:
    global_id: str
    features: "any"  # np.ndarray
    first_seen: float
    last_seen: float
    total_visits: int = 1
    camera_history: list = field(default_factory=list)
