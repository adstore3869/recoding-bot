"""
실시간 대시보드 & REST API 서버
- FastAPI 기반
- 실시간 트래킹 현황, 분석 결과, 인물 조회 제공
"""

import logging
import time
from datetime import datetime

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

app = FastAPI(title="Multi-Camera Tracking Dashboard", version="1.0.0")

# 전역 참조 (메인 앱에서 주입)
_db = None
_reid = None
_behavior = None
_camera_manager = None
_face_recognizer = None
_ai_analyzer = None


def init_dashboard(db, reid, behavior, camera_manager,
                   face_recognizer=None, ai_analyzer=None):
    global _db, _reid, _behavior, _camera_manager, _face_recognizer, _ai_analyzer
    _db = db
    _reid = reid
    _behavior = behavior
    _camera_manager = camera_manager
    _face_recognizer = face_recognizer
    _ai_analyzer = ai_analyzer


# ── REST API ──


@app.get("/api/persons")
def get_persons(limit: int = Query(50, ge=1, le=500)):
    """현재 추적 중인 인물 목록"""
    if not _reid:
        return {"persons": []}

    persons = _reid.get_all_persons()
    result = []
    for gid, p in list(persons.items())[:limit]:
        result.append({
            "global_id": p.global_id,
            "first_seen": datetime.fromtimestamp(p.first_seen).isoformat(),
            "last_seen": datetime.fromtimestamp(p.last_seen).isoformat(),
            "total_visits": p.total_visits,
            "camera_history": p.camera_history,
        })

    result.sort(key=lambda x: x["last_seen"], reverse=True)
    return {"persons": result, "total": len(persons)}


@app.get("/api/persons/{global_id}")
def get_person_detail(global_id: str):
    """특정 인물 상세 정보 + 행동 여정"""
    if not _db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    person = _db.get_person(global_id)
    if not person:
        raise HTTPException(status_code=404, detail=f"Person {global_id} not found")

    journey = _db.get_person_journey(global_id)
    behavior_state = _behavior.get_person_state(global_id) if _behavior else None

    return {
        "person": person,
        "journey": journey,
        "current_zone": behavior_state.current_zone if behavior_state else None,
        "total_dwell_time": behavior_state.total_dwell_time if behavior_state else 0,
    }


@app.get("/api/analytics/summary")
def get_analytics_summary(days: int = Query(30, ge=1, le=365)):
    """전체 분석 요약"""
    if not _db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    return {
        "period_days": days,
        "total_visitors": _db.get_visit_count(days),
        "behavior_stats": _db.get_behavior_stats(days),
        "peak_hours": _db.get_peak_hours(days),
        "returning_visitors": _db.get_returning_visitors(days),
        "zone_analytics": _db.get_zone_analytics(days),
    }


@app.get("/api/analytics/zones")
def get_zone_analytics(days: int = Query(30, ge=1, le=365)):
    """존별 분석"""
    if not _db:
        raise HTTPException(status_code=503, detail="Database not initialized")
    return _db.get_zone_analytics(days)


@app.get("/api/analytics/zones/live")
def get_live_zone_occupancy():
    """실시간 존별 인원 현황"""
    if not _behavior:
        return {}
    return _behavior.get_zone_occupancy()


@app.get("/api/events")
def get_recent_events(limit: int = Query(100, ge=1, le=1000)):
    """최근 행동 이벤트"""
    if not _behavior:
        return {"events": []}

    events = _behavior.get_all_events()[-limit:]
    return {
        "events": [
            {
                "person_id": e.person_id,
                "camera_id": e.camera_id,
                "behavior_type": e.behavior_type.value,
                "timestamp": datetime.fromtimestamp(e.timestamp).isoformat(),
                "zone_name": e.zone_name,
                "duration": e.duration,
            }
            for e in reversed(events)
        ]
    }


# ── 얼굴 인식 API ──

@app.get("/api/faces")
def get_faces(limit: int = Query(50, ge=1, le=500)):
    """인식된 얼굴 목록 (촬영 횟수, 신뢰도 포함)"""
    if _face_recognizer:
        faces = _face_recognizer.get_all_faces()
        result = []
        for fid, rec in list(faces.items())[:limit]:
            result.append({
                "face_id": rec.face_id,
                "sample_count": rec.sample_count,
                "confidence": round(rec.confidence_score, 3),
                "first_seen": datetime.fromtimestamp(rec.first_seen).isoformat(),
                "last_seen": datetime.fromtimestamp(rec.last_seen).isoformat(),
                "camera_history": rec.camera_history,
            })
        result.sort(key=lambda x: x["sample_count"], reverse=True)
        return {"faces": result, "total": len(faces)}
    if _db:
        return {"faces": _db.get_all_faces(limit), "total": 0}
    return {"faces": [], "total": 0}


@app.get("/api/faces/{face_id}")
def get_face_detail(face_id: str):
    """특정 얼굴 상세 정보"""
    if _face_recognizer:
        rec = _face_recognizer.get_face(face_id)
        if rec:
            return {
                "face_id": rec.face_id,
                "sample_count": rec.sample_count,
                "confidence": round(rec.confidence_score, 3),
                "first_seen": datetime.fromtimestamp(rec.first_seen).isoformat(),
                "last_seen": datetime.fromtimestamp(rec.last_seen).isoformat(),
                "camera_history": rec.camera_history,
                "snapshot_path": rec.snapshot_path,
            }
    if _db:
        face = _db.get_face(face_id)
        if face:
            return face
    raise HTTPException(status_code=404, detail=f"Face {face_id} not found")


@app.get("/api/faces/stats")
def get_face_stats():
    """얼굴 인식 시스템 통계"""
    if not _face_recognizer:
        return {}
    return _face_recognizer.get_recognition_stats()


# ── AI 분석 API ──

@app.get("/api/ai/analyses")
def get_ai_analyses(camera_id: str | None = None,
                    limit: int = Query(20, ge=1, le=100)):
    """AI 분석 결과 목록"""
    if _ai_analyzer:
        return {"analyses": _ai_analyzer.get_recent_results(limit, camera_id)}
    if _db:
        return {"analyses": _db.get_ai_analyses(camera_id, limit)}
    return {"analyses": []}


@app.get("/api/ai/latest/{camera_id}")
def get_ai_latest(camera_id: str):
    """특정 카메라의 최신 AI 분석 결과"""
    if _ai_analyzer:
        result = _ai_analyzer.get_latest_result(camera_id)
        if result:
            return result
    raise HTTPException(status_code=404, detail="No analysis found")


@app.get("/api/status")
def get_status_v2():
    """시스템 전체 상태 (얼굴 + AI 포함)"""
    face_stats = _face_recognizer.get_recognition_stats() if _face_recognizer else {}
    return {
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "cameras_active": _camera_manager.camera_count if _camera_manager else 0,
        "persons_tracked": _reid.get_person_count() if _reid else 0,
        "faces_registered": face_stats.get("total", 0),
        "faces_high_confidence": face_stats.get("high_confidence", 0),
        "ai_enabled": bool(_ai_analyzer and _ai_analyzer.api_key),
    }


# ── 대시보드 HTML ──

@app.get("/", response_class=HTMLResponse)
def dashboard_page():
    return """
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multi-Camera Tracking Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', sans-serif; background: #0f0f23; color: #e0e0e0; }
        .header { background: #1a1a3e; padding: 20px 30px; border-bottom: 2px solid #00d4ff; }
        .header h1 { color: #00d4ff; font-size: 1.5em; }
        .container { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; padding: 20px; }
        .card { background: #1a1a3e; border-radius: 12px; padding: 20px; border: 1px solid #2a2a5e; }
        .card h2 { color: #00d4ff; margin-bottom: 15px; font-size: 1.1em; }
        .stat-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
        .stat-item { background: #0f0f23; padding: 15px; border-radius: 8px; text-align: center; }
        .stat-value { font-size: 2em; font-weight: bold; color: #00ff88; }
        .stat-label { font-size: 0.85em; color: #888; margin-top: 5px; }
        .event-list { max-height: 400px; overflow-y: auto; }
        .event-item { padding: 10px; border-bottom: 1px solid #2a2a5e; display: flex; justify-content: space-between; }
        .event-type { padding: 2px 8px; border-radius: 4px; font-size: 0.8em; font-weight: bold; }
        .event-type.entrance { background: #00ff8833; color: #00ff88; }
        .event-type.payment { background: #ff444433; color: #ff4444; }
        .event-type.interest { background: #ffaa0033; color: #ffaa00; }
        .event-type.dwelling { background: #00aaff33; color: #00aaff; }
        .event-type.browsing { background: #aa44ff33; color: #aa44ff; }
        .person-table { width: 100%; border-collapse: collapse; }
        .person-table th, .person-table td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #2a2a5e; }
        .person-table th { color: #00d4ff; }
        .zone-bar { height: 24px; background: #0f0f23; border-radius: 4px; margin: 5px 0; overflow: hidden; }
        .zone-fill { height: 100%; border-radius: 4px; transition: width 0.5s; display: flex; align-items: center; padding: 0 8px; font-size: 0.8em; }
        #refresh-time { color: #666; font-size: 0.85em; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Multi-Camera Tracking Dashboard</h1>
        <span id="refresh-time"></span>
    </div>
    <div class="container">
        <div class="card">
            <h2>System Status</h2>
            <div class="stat-grid">
                <div class="stat-item">
                    <div class="stat-value" id="active-cameras">-</div>
                    <div class="stat-label">Active Cameras</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="tracked-persons">-</div>
                    <div class="stat-label">Tracked Persons</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="total-visitors">-</div>
                    <div class="stat-label">Total Visitors (30d)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="returning-count">-</div>
                    <div class="stat-label">Returning Visitors</div>
                </div>
            </div>
        </div>

        <div class="card">
            <h2>Zone Occupancy (Live)</h2>
            <div id="zone-occupancy"></div>
        </div>

        <div class="card">
            <h2>Recent Events</h2>
            <div class="event-list" id="event-list"></div>
        </div>

        <div class="card">
            <h2>Recent Persons</h2>
            <table class="person-table">
                <thead><tr><th>ID</th><th>Visits</th><th>Last Seen</th><th>Cameras</th></tr></thead>
                <tbody id="person-list"></tbody>
            </table>
        </div>

        <div class="card">
            <h2>Face Recognition</h2>
            <div class="stat-grid">
                <div class="stat-item">
                    <div class="stat-value" id="faces-total">-</div>
                    <div class="stat-label">Registered Faces</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="faces-confident">-</div>
                    <div class="stat-label">High Confidence</div>
                </div>
            </div>
            <table class="person-table" style="margin-top:10px">
                <thead><tr><th>Face ID</th><th>Samples</th><th>Confidence</th><th>Cameras</th></tr></thead>
                <tbody id="face-list"></tbody>
            </table>
        </div>

        <div class="card">
            <h2>AI Scene Analysis</h2>
            <div id="ai-status" style="margin-bottom:10px;font-size:0.85em;color:#888"></div>
            <div class="event-list" id="ai-analyses"></div>
        </div>

        <div class="card">
            <h2>Behavior Stats (30d)</h2>
            <div id="behavior-stats"></div>
        </div>

        <div class="card">
            <h2>Peak Hours (30d)</h2>
            <div id="peak-hours"></div>
        </div>
    </div>

    <script>
        const COLORS = {entrance:'#00ff88',payment:'#ff4444',interest:'#ffaa00',dwelling:'#00aaff',browsing:'#aa44ff',passing:'#666',exit:'#888'};

        async function fetchJSON(url) {
            const r = await fetch(url);
            return r.json();
        }

        async function refresh() {
            try {
                const [status, analytics, events, persons, zones, faces, aiData] = await Promise.all([
                    fetchJSON('/api/status'),
                    fetchJSON('/api/analytics/summary?days=30'),
                    fetchJSON('/api/events?limit=20'),
                    fetchJSON('/api/persons?limit=10'),
                    fetchJSON('/api/analytics/zones/live'),
                    fetchJSON('/api/faces?limit=10'),
                    fetchJSON('/api/ai/analyses?limit=5'),
                ]);

                document.getElementById('active-cameras').textContent = status.cameras_active;
                document.getElementById('tracked-persons').textContent = status.persons_tracked;
                document.getElementById('total-visitors').textContent = analytics.total_visitors;
                document.getElementById('returning-count').textContent = (analytics.returning_visitors||[]).length;

                // Faces
                document.getElementById('faces-total').textContent = status.faces_registered || 0;
                document.getElementById('faces-confident').textContent = status.faces_high_confidence || 0;
                const fl = document.getElementById('face-list');
                fl.innerHTML = (faces.faces||[]).map(f => {
                    const confPct = Math.round((f.confidence||0)*100);
                    const confColor = confPct>70?'#00ff88':confPct>40?'#ffaa00':'#ff4444';
                    return `<tr><td>${f.face_id}</td><td>${f.sample_count}</td><td style="color:${confColor}">${confPct}%</td><td>${(f.camera_history||[]).join(', ')}</td></tr>`;
                }).join('');

                // AI Analyses
                const aiEl = document.getElementById('ai-analyses');
                const aiStatus = document.getElementById('ai-status');
                aiStatus.textContent = status.ai_enabled ? 'AI Analysis: Active' : 'AI Analysis: No API key configured';
                aiStatus.style.color = status.ai_enabled ? '#00ff88' : '#ff4444';
                aiEl.innerHTML = (aiData.analyses||[]).map(a =>
                    `<div class="event-item" style="flex-direction:column;gap:5px">
                        <div style="display:flex;justify-content:space-between"><small style="color:#00d4ff">${a.camera_id}</small><small>${new Date(a.timestamp*1000).toLocaleTimeString()}</small></div>
                        <div style="font-size:0.9em">${a.summary}</div>
                        ${(a.notable_events||[]).length?'<div style="font-size:0.8em;color:#ffaa00">'+a.notable_events.join(' | ')+'</div>':''}
                    </div>`
                ).join('') || '<div style="color:#666;padding:10px">No analyses yet</div>';

                // Events
                const el = document.getElementById('event-list');
                el.innerHTML = (events.events||[]).map(e =>
                    `<div class="event-item"><span class="event-type ${e.behavior_type}">${e.behavior_type}</span><span>${e.person_id}</span><span>${e.timestamp.split('T')[1]?.substring(0,8)||''}</span></div>`
                ).join('');

                // Persons
                const pl = document.getElementById('person-list');
                pl.innerHTML = (persons.persons||[]).map(p =>
                    `<tr><td>${p.global_id}</td><td>${p.total_visits}</td><td>${p.last_seen.split('T')[1]?.substring(0,8)||''}</td><td>${(p.camera_history||[]).join(', ')}</td></tr>`
                ).join('');

                // Zone occupancy
                const zo = document.getElementById('zone-occupancy');
                const maxOcc = Math.max(1, ...Object.values(zones));
                zo.innerHTML = Object.entries(zones).map(([name, count]) =>
                    `<div><small>${name}</small><div class="zone-bar"><div class="zone-fill" style="width:${(count/maxOcc)*100}%;background:#00d4ff">${count}</div></div></div>`
                ).join('');

                // Behavior stats
                const bs = document.getElementById('behavior-stats');
                const bstats = analytics.behavior_stats || {};
                const maxB = Math.max(1, ...Object.values(bstats));
                bs.innerHTML = Object.entries(bstats).map(([type, count]) =>
                    `<div><small>${type}</small><div class="zone-bar"><div class="zone-fill" style="width:${(count/maxB)*100}%;background:${COLORS[type]||'#666'}">${count}</div></div></div>`
                ).join('');

                // Peak hours
                const ph = document.getElementById('peak-hours');
                const hours = analytics.peak_hours || {};
                const maxH = Math.max(1, ...Object.values(hours));
                ph.innerHTML = Array.from({length:24},(_, i) => i).map(h =>
                    `<div style="display:inline-block;width:${100/24}%;vertical-align:bottom;text-align:center"><div style="height:${((hours[h]||0)/maxH)*80}px;background:#00d4ff;margin:0 1px;border-radius:2px 2px 0 0"></div><small style="font-size:0.6em">${h}</small></div>`
                ).join('');

                document.getElementById('refresh-time').textContent = 'Updated: ' + new Date().toLocaleTimeString();
            } catch(e) { console.error('Refresh error:', e); }
        }

        refresh();
        setInterval(refresh, 3000);
    </script>
</body>
</html>
"""
