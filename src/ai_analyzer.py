"""
외부 AI API 기반 영상 분석 모듈
- Claude Vision / OpenAI GPT-4V / Google Gemini 지원
- 실시간 프레임을 AI에게 전송하여 상황 분석
- 인물 행동, 상호작용, 매장 상황 등을 자연어로 분석
- 분석 결과를 구조화된 데이터로 변환하여 DB 저장
"""

import base64
import io
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class AIProvider(str, Enum):
    ANTHROPIC = "anthropic"   # Claude
    OPENAI = "openai"         # GPT-4V
    GOOGLE = "google"         # Gemini


@dataclass
class AnalysisResult:
    """AI 분석 결과"""
    timestamp: float
    camera_id: str
    provider: str
    summary: str                           # 전체 상황 요약
    person_count: int = 0
    persons: list[dict] = field(default_factory=list)  # 개별 인물 분석
    scene_description: str = ""            # 장면 설명
    notable_events: list[str] = field(default_factory=list)  # 주목할 이벤트
    raw_response: str = ""                 # AI 원본 응답


ANALYSIS_PROMPT = """이 CCTV 영상 프레임을 분석해주세요. 다음 정보를 JSON 형식으로 반환해주세요:

{
  "summary": "전체 장면 요약 (1-2문장)",
  "person_count": 감지된 사람 수,
  "persons": [
    {
      "position": "화면 내 위치 (예: 좌측 상단, 중앙 등)",
      "estimated_age_group": "연령대 추정 (아동/청소년/20대/30대/40대/50대/60대+)",
      "gender_estimate": "성별 추정 (남성/여성/불명)",
      "clothing": "의상 설명",
      "action": "현재 행동 (예: 상품 관찰, 결제 중, 대화 중, 이동 중, 대기 중)",
      "carrying_items": "소지품 (가방, 장바구니 등)",
      "attention_target": "관심 대상 (상품, 매대, 계산대, 휴대폰 등)"
    }
  ],
  "scene_description": "매장/공간 상태 설명",
  "notable_events": ["주목할 이벤트 목록 (구매 행동, 상호작용, 혼잡도 변화 등)"],
  "crowd_density": "혼잡도 (한산/보통/혼잡/매우혼잡)",
  "recommendations": ["운영 개선 제안사항"]
}

반드시 유효한 JSON만 반환하세요. 추가 설명 없이 JSON만 출력하세요."""


class AIAnalyzer:
    """외부 AI API를 통한 실시간 영상 분석"""

    def __init__(self, provider: str = "anthropic",
                 api_key: str | None = None,
                 model: str | None = None,
                 analysis_interval: float = 10.0,
                 max_image_size: int = 1024):
        self.provider = AIProvider(provider)
        self.api_key = api_key or os.environ.get(self._env_key_name())
        self.model = model or self._default_model()
        self.analysis_interval = analysis_interval
        self.max_image_size = max_image_size

        self._results: list[AnalysisResult] = []
        self._results_lock = threading.Lock()
        self._last_analysis: dict[str, float] = {}  # camera_id → timestamp

        if not self.api_key:
            logger.warning(
                f"AI API 키가 설정되지 않음 (환경변수: {self._env_key_name()}). "
                "AI 분석 기능이 비활성화됩니다."
            )

        logger.info(f"AIAnalyzer 초기화 (provider={self.provider.value}, model={self.model})")

    def _env_key_name(self) -> str:
        return {
            AIProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
            AIProvider.OPENAI: "OPENAI_API_KEY",
            AIProvider.GOOGLE: "GOOGLE_API_KEY",
        }[self.provider]

    def _default_model(self) -> str:
        return {
            AIProvider.ANTHROPIC: "claude-sonnet-4-5-20250929",
            AIProvider.OPENAI: "gpt-4o",
            AIProvider.GOOGLE: "gemini-2.0-flash",
        }[self.provider]

    def _encode_frame(self, frame: np.ndarray) -> str:
        """프레임을 base64 인코딩된 JPEG로 변환"""
        h, w = frame.shape[:2]
        if max(h, w) > self.max_image_size:
            scale = self.max_image_size / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode("utf-8")

    def should_analyze(self, camera_id: str) -> bool:
        """분석 간격 체크"""
        if not self.api_key:
            return False
        now = time.time()
        last = self._last_analysis.get(camera_id, 0)
        return (now - last) >= self.analysis_interval

    def analyze_frame(self, frame: np.ndarray, camera_id: str,
                      face_ids: list[str] | None = None) -> AnalysisResult | None:
        """
        프레임을 AI API로 분석.
        face_ids가 주어지면 프롬프트에 이미 식별된 얼굴 정보 포함.
        """
        if not self.api_key:
            return None

        if not self.should_analyze(camera_id):
            return None

        now = time.time()
        self._last_analysis[camera_id] = now

        image_b64 = self._encode_frame(frame)

        # 추가 컨텍스트
        extra_context = ""
        if face_ids:
            extra_context = f"\n현재 식별된 인물 ID: {', '.join(face_ids)}"

        prompt = ANALYSIS_PROMPT + extra_context

        try:
            if self.provider == AIProvider.ANTHROPIC:
                raw = self._call_anthropic(image_b64, prompt)
            elif self.provider == AIProvider.OPENAI:
                raw = self._call_openai(image_b64, prompt)
            elif self.provider == AIProvider.GOOGLE:
                raw = self._call_google(image_b64, prompt)
            else:
                logger.error(f"지원하지 않는 AI provider: {self.provider}")
                return None

            result = self._parse_response(raw, camera_id, now)

            with self._results_lock:
                self._results.append(result)
                # 최근 500건만 유지
                if len(self._results) > 500:
                    self._results = self._results[-500:]

            logger.info(
                f"AI 분석 완료 (cam={camera_id}): "
                f"{result.person_count}명 감지, {len(result.notable_events)}개 이벤트"
            )
            return result

        except Exception as e:
            logger.error(f"AI 분석 실패 (cam={camera_id}): {e}")
            return None

    def _call_anthropic(self, image_b64: str, prompt: str) -> str:
        """Anthropic Claude API 호출"""
        import httpx

        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 2048,
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["content"][0]["text"]

    def _call_openai(self, image_b64: str, prompt: str) -> str:
        """OpenAI GPT-4V API 호출"""
        import httpx

        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 2048,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}",
                            },
                        },
                    ],
                }],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    def _call_google(self, image_b64: str, prompt: str) -> str:
        """Google Gemini API 호출"""
        import httpx

        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            params={"key": self.api_key},
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": image_b64,
                            },
                        },
                    ],
                }],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _parse_response(self, raw: str, camera_id: str,
                        timestamp: float) -> AnalysisResult:
        """AI 응답을 구조화된 결과로 파싱"""
        # JSON 블록 추출
        json_str = raw.strip()
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("AI 응답 JSON 파싱 실패, 원본 텍스트 사용")
            return AnalysisResult(
                timestamp=timestamp,
                camera_id=camera_id,
                provider=self.provider.value,
                summary=raw[:500],
                raw_response=raw,
            )

        return AnalysisResult(
            timestamp=timestamp,
            camera_id=camera_id,
            provider=self.provider.value,
            summary=parsed.get("summary", ""),
            person_count=parsed.get("person_count", 0),
            persons=parsed.get("persons", []),
            scene_description=parsed.get("scene_description", ""),
            notable_events=parsed.get("notable_events", []),
            raw_response=raw,
        )

    def analyze_frame_async(self, frame: np.ndarray, camera_id: str,
                            face_ids: list[str] | None = None):
        """비동기 분석 (별도 스레드에서 실행)"""
        if not self.should_analyze(camera_id):
            return
        self._last_analysis[camera_id] = time.time()
        thread = threading.Thread(
            target=self.analyze_frame,
            args=(frame.copy(), camera_id, face_ids),
            daemon=True,
        )
        thread.start()

    # ── 조회 ──

    def get_recent_results(self, limit: int = 20,
                           camera_id: str | None = None) -> list[dict]:
        with self._results_lock:
            results = list(self._results)

        if camera_id:
            results = [r for r in results if r.camera_id == camera_id]

        results = results[-limit:]
        return [
            {
                "timestamp": r.timestamp,
                "camera_id": r.camera_id,
                "provider": r.provider,
                "summary": r.summary,
                "person_count": r.person_count,
                "persons": r.persons,
                "scene_description": r.scene_description,
                "notable_events": r.notable_events,
            }
            for r in reversed(results)
        ]

    def get_latest_result(self, camera_id: str) -> dict | None:
        with self._results_lock:
            for r in reversed(self._results):
                if r.camera_id == camera_id:
                    return {
                        "timestamp": r.timestamp,
                        "camera_id": r.camera_id,
                        "summary": r.summary,
                        "person_count": r.person_count,
                        "persons": r.persons,
                        "notable_events": r.notable_events,
                    }
        return None
