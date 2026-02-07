"""AI 분석기 모듈 테스트"""

import time

import numpy as np
import pytest

from src.ai_analyzer import AIAnalyzer, AIProvider, AnalysisResult


class TestAIAnalyzer:
    def test_init_without_key(self):
        """API 키 없이 초기화"""
        analyzer = AIAnalyzer(provider="anthropic", api_key=None)
        assert analyzer.api_key is None

    def test_should_analyze_without_key(self):
        """API 키 없으면 분석 비활성화"""
        analyzer = AIAnalyzer(provider="anthropic", api_key=None)
        assert analyzer.should_analyze("cam_01") is False

    def test_should_analyze_interval(self):
        """분석 간격 체크"""
        analyzer = AIAnalyzer(
            provider="anthropic", api_key="test-key",
            analysis_interval=5.0,
        )
        assert analyzer.should_analyze("cam_01") is True
        analyzer._last_analysis["cam_01"] = time.time()
        assert analyzer.should_analyze("cam_01") is False

    def test_encode_frame(self):
        """프레임 base64 인코딩"""
        analyzer = AIAnalyzer(provider="anthropic", api_key="test")
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        b64 = analyzer._encode_frame(frame)
        assert isinstance(b64, str)
        assert len(b64) > 0

    def test_encode_frame_resize(self):
        """큰 이미지 리사이즈"""
        analyzer = AIAnalyzer(
            provider="anthropic", api_key="test", max_image_size=256,
        )
        frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        b64 = analyzer._encode_frame(frame)
        assert isinstance(b64, str)

    def test_parse_valid_json(self):
        """유효한 JSON 응답 파싱"""
        analyzer = AIAnalyzer(provider="anthropic", api_key="test")
        raw = '{"summary":"2명 감지","person_count":2,"persons":[],"scene_description":"매장","notable_events":["입장"]}'
        result = analyzer._parse_response(raw, "cam_01", time.time())
        assert result.summary == "2명 감지"
        assert result.person_count == 2
        assert result.notable_events == ["입장"]

    def test_parse_json_with_markdown(self):
        """마크다운 코드블록 포함 응답 파싱"""
        analyzer = AIAnalyzer(provider="anthropic", api_key="test")
        raw = '```json\n{"summary":"테스트","person_count":1,"persons":[],"scene_description":"","notable_events":[]}\n```'
        result = analyzer._parse_response(raw, "cam_01", time.time())
        assert result.summary == "테스트"
        assert result.person_count == 1

    def test_parse_invalid_json(self):
        """잘못된 JSON → 원본 텍스트 사용"""
        analyzer = AIAnalyzer(provider="anthropic", api_key="test")
        raw = "이것은 JSON이 아닙니다."
        result = analyzer._parse_response(raw, "cam_01", time.time())
        assert result.summary == raw

    def test_get_recent_results(self):
        """최근 결과 조회"""
        analyzer = AIAnalyzer(provider="anthropic", api_key="test")
        analyzer._results.append(AnalysisResult(
            timestamp=time.time(),
            camera_id="cam_01",
            provider="anthropic",
            summary="테스트 분석",
            person_count=3,
        ))
        results = analyzer.get_recent_results(limit=10)
        assert len(results) == 1
        assert results[0]["summary"] == "테스트 분석"

    def test_get_results_by_camera(self):
        """카메라별 결과 필터링"""
        analyzer = AIAnalyzer(provider="anthropic", api_key="test")
        now = time.time()
        analyzer._results.extend([
            AnalysisResult(timestamp=now, camera_id="cam_01", provider="anthropic", summary="A"),
            AnalysisResult(timestamp=now, camera_id="cam_02", provider="anthropic", summary="B"),
        ])
        results = analyzer.get_recent_results(camera_id="cam_01")
        assert len(results) == 1
        assert results[0]["camera_id"] == "cam_01"

    def test_provider_enum(self):
        assert AIProvider("anthropic") == AIProvider.ANTHROPIC
        assert AIProvider("openai") == AIProvider.OPENAI
        assert AIProvider("google") == AIProvider.GOOGLE

    def test_default_models(self):
        a = AIAnalyzer(provider="anthropic", api_key="test")
        assert "claude" in a.model or "sonnet" in a.model
        o = AIAnalyzer(provider="openai", api_key="test")
        assert "gpt" in o.model
        g = AIAnalyzer(provider="google", api_key="test")
        assert "gemini" in g.model
