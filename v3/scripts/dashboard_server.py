"""ParcelVision AI V3 — 실시간 웹 대시보드 & 141장 골판지 상자 라벨 검토 통합 서버.

실행:
  .venv/bin/python v3/scripts/dashboard_server.py --port 8790 --autostart camera:0
브라우저 접속:
  http://127.0.0.1:8790
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_v3 import (  # noqa: E402
    BLUE, BoxReviewStore, DEFECT_CLASSES, DEFAULT_WEIGHTS, GREEN, NORMAL_CLASSES,
    ParcelDetectorEngine, RED, ROOT, RealtimeStreamController, UPLOADED_BOXES_DIR,
    V2_DIR, V3_DIR, YELLOW, imread_safe,
)

import cv2  # noqa: E402


DASHBOARD_HTML = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ParcelVision AI V4 — 지도학습 이중 판정 실시간 관제 & 검사 이력 대시보드</title>
<style>
:root{
  --bg:#0b1120;--panel:#131c31;--panel2:#1b2742;--border:#2c3b5e;
  --txt:#f1f5f9;--muted:#94a3b8;--blue:#3b82f6;--yellow:#facc15;
  --green:#10b981;--red:#ef4444;--amber:#f59e0b;
}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--txt)}
header{display:flex;align-items:center;justify-content:space-between;padding:12px 22px;background:#090e1a;border-bottom:1px solid var(--border);flex-wrap:wrap;gap:10px}
.brand{display:flex;align-items:center;gap:12px}
.brand h1{font-size:18px;margin:0;letter-spacing:-0.3px}
.pill{font-size:12px;padding:4px 10px;border-radius:999px;font-weight:700;border:1px solid var(--border);background:var(--panel2)}
.pill.ok{background:rgba(16,185,129,.15);color:#34d399;border-color:#059669}
.pill.warn{background:rgba(250,204,21,.15);color:var(--yellow);border-color:#ca8a04}
.pill.err{background:rgba(239,68,68,.18);color:#fca5a5;border-color:#dc2626}
.tabs{display:flex;gap:8px}
.tab-btn{padding:8px 16px;border-radius:8px;border:1px solid var(--border);background:var(--panel);color:var(--txt);cursor:pointer;font-weight:600;font-size:14px}
.tab-btn.active{background:var(--blue);border-color:var(--blue);color:#fff}
main{max-width:1480px;margin:0 auto;padding:16px 20px}
.grid-dash{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:16px}
.grid-dash>*{min-width:0}
#secDash .grid-dash{grid-template-columns:minmax(0,1.6fr) minmax(0,1fr)}
#secDash .video-wrap{min-height:0;aspect-ratio:16/9}
#secDash .video-wrap img{width:100%;height:100%;object-fit:contain}
#secDash .kpis{grid-template-columns:repeat(auto-fit,minmax(105px,1fr))}
#secDash .card{min-width:0;overflow-x:auto}
#secDash #jsonOut{max-width:100%;overflow:auto}
#analysisStatus{font-size:15px!important;font-weight:700}
@media(max-width:1050px){.grid-dash,#secDash .grid-dash{grid-template-columns:minmax(0,1fr)}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px}
.card h2{margin:0 0 12px;font-size:15px;color:#cbd5e1;display:flex;align-items:center;justify-content:space-between}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}
select,input[type=text],input[type=number],textarea{background:var(--panel2);color:var(--txt);border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:13px}
button.btn{padding:8px 14px;border-radius:8px;border:1px solid var(--border);background:var(--panel2);color:var(--txt);cursor:pointer;font-weight:700;font-size:13px}
button.btn:hover{filter:brightness(1.12)}
button.start{background:#2563eb;border-color:#2563eb}
button.pause{background:#d97706;border-color:#d97706}
button.stop{background:#dc2626;border-color:#dc2626}
.video-wrap{position:relative;background:#050811;border-radius:10px;overflow:hidden;border:1px solid var(--border);min-height:360px;display:flex;align-items:center;justify-content:center}
.video-wrap img{width:100%;height:auto;display:block}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.kpi{background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:10px 12px}
.kpi .lbl{font-size:11px;color:var(--muted);margin-bottom:4px}
.kpi .val{font-size:22px;font-weight:800}
.alert{padding:10px 12px;border-radius:8px;font-size:13px;line-height:1.45;margin-bottom:12px}
.alert.err{background:rgba(239,68,68,.15);border:1px solid #dc2626;color:#fecaca}
.alert.info{background:rgba(59,130,246,.13);border:1px solid #2563eb;color:#bfdbfe}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:7px 8px;border-bottom:1px solid var(--border);text-align:left}
th{color:var(--muted);font-weight:600}
pre{background:#070b14;border:1px solid var(--border);border-radius:8px;padding:12px;font-size:12px;max-height:300px;overflow:auto;color:#a5f3fc;margin:0}
.hidden{display:none!important}
/* Review Tab */
.rev-layout{display:grid;grid-template-columns:340px 1fr 360px;gap:16px}
@media(max-width:1200px){.rev-layout{grid-template-columns:1fr}}
.rev-list{max-height:72vh;overflow-y:auto;display:flex;flex-direction:column;gap:5px}
.rev-item{padding:8px 10px;border-radius:8px;background:var(--panel2);border:1px solid transparent;cursor:pointer;display:flex;justify-content:space-between;align-items:center;font-size:13px}
.rev-item.active{border-color:var(--blue);background:#1e3a5f}
.badge-sm{font-size:11px;padding:2px 7px;border-radius:999px;font-weight:700}
.b-cand{background:rgba(59,130,246,.22);color:#93c5fd}
.b-rev{background:rgba(250,204,21,.18);color:var(--yellow)}
.b-done{background:rgba(16,185,129,.22);color:#6ee7b7}
.b-def{background:rgba(239,68,68,.24);color:#fca5a5}
.dropzone{border:2px dashed #3b82f6;border-radius:12px;padding:28px 18px;text-align:center;background:rgba(37,99,235,.08);cursor:pointer;transition:.15s}
.dropzone:hover,.dropzone.drag{background:rgba(37,99,235,.18);border-color:#60a5fa}
.prob-row{display:flex;align-items:center;gap:8px;margin:5px 0;font-size:12px}
.prob-bar-bg{flex:1;height:10px;background:#0b1120;border-radius:999px;overflow:hidden;border:1px solid var(--border)}
.prob-bar-fg{height:100%;border-radius:999px}
.cls-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:10px 0}
.cls-btn{padding:10px;border-radius:8px;border:1px solid var(--border);background:var(--panel2);color:var(--txt);cursor:pointer;font-weight:700;text-align:left;font-size:13px}
.cls-btn.rec{border-color:var(--blue);box-shadow:0 0 0 1px var(--blue) inset}
.cls-btn.selected{background:#059669;border-color:#10b981;color:#fff}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>ParcelVision AI V4</h1>
    <span id="hdrModel" class="pill">모델 확인 중...</span>
    <span id="hdrCam" class="pill">카메라 대기</span>
    <span id="hdrCondMode" class="pill ok">판별 모드: V4 이중 판정 실시간 분석</span>
  </div>
  <div class="tabs">
    <button id="tabBtnDash" class="tab-btn active" onclick="switchTab('dash')">📹 실시간 카메라 대시보드</button>
    <button id="tabBtnPhoto" class="tab-btn" onclick="switchTab('photo')">📸 단일 사진 판별</button>
    <button id="tabBtnRev" class="tab-btn" onclick="switchTab('rev')">📦 상자 판별·검토 대시보드</button>
  </div>
</header>

<main>
  <!-- TAB 1: REALTIME DASHBOARD -->
  <section id="secDash">
    <div class="grid-dash">
      <div class="card">
        <h2>
          <span>실시간 영상 및 객체 검출 뷰어</span>
          <span id="lblState" class="pill">STOPPED</span>
        </h2>
        <div class="controls">
          <select id="selSource" style="min-width:240px"></select>
          <select id="selCondMode" onchange="sendCtrl('start')" title="정상·불량 판별 모드 선택">
            <option value="ai_clip" selected>🛡️ 지도학습 보수 모드 (미학습 외관 검토 필요 / V3 호환)</option>
            <option value="v4_hybrid">🔍 V4 외관 참고 모드 (CLIP 추정은 최종 판정에 미반영)</option>
            <option value="unverified_only">🔒 탐지 전용 보수 모드 (UNVERIFIED 고정)</option>
          </select>
          <label style="font-size:12px;color:var(--muted)">Conf
            <input id="inpConf" type="number" step="0.05" min="0.10" max="0.90" value="0.25" style="width:64px">
          </label>
          <label style="font-size:12px;color:var(--muted)"><input id="chkMirror" type="checkbox" checked onchange="sendCtrl('start')"> 좌우 반전 (거울 모드)</label>
          <button id="btnStart" class="btn start" onclick="sendCtrl('start')">▶ 시작</button>
          <button id="btnPause" class="btn pause" onclick="sendCtrl('pause')">⏸ 일시정지</button>
          <button id="btnStop" class="btn stop" onclick="sendCtrl('stop')">⏹ 종료</button>
        </div>

        <div id="camErrBox" class="alert err hidden"></div>

        <div class="video-wrap">
          <img id="liveImg" src="/api/frame.jpg" alt="실시간 택배 검사 및 정상·불량 표시">
        </div>
        <div style="font-size:12px;color:var(--muted);margin:10px 0" id="analysisStatus">AI 분석 결과 대기 중</div>
        <details style="margin-top:10px;font-size:12px;color:var(--muted)">
          <summary style="cursor:pointer;color:#93c5fd;font-weight:600">OS별 카메라 권한 안내 (macOS / Windows) 및 색상 범례</summary>
          <div style="padding:8px 4px;line-height:1.55">
            • <b>macOS 카메라 권한</b>: <code>시스템 설정 &gt; 개인정보 보호 및 보안 &gt; 카메라</code>에서 실행 터미널/IDE 허용<br>
            • <b>Windows 카메라 권한</b>: <code>Windows 설정 &gt; 개인 정보 및 보안 &gt; 카메라</code>에서 <code>데스크톱 앱에서 카메라에 액세스하도록 허용</code> 켬<br>
            • <b>색상 규칙</b>: 현재 객체 인식 전용 가중치(50 Epoch)만 로드되어 있으므로 객체 박스는 <b style="color:#60a5fa">파란색</b>, 상태 배지는 <b style="color:#facc15">노란색(UNVERIFIED)</b>으로만 표시됩니다. (초록/빨강은 향후 5클래스 정상·불량 모델 독립 검증 전까지 비활성)<br>
            • <b>거울 모드</b>: 화면만 좌우 반전되며 JSON과 로봇 연동 좌표는 원본 기준입니다.<br>
            • <b>로봇팔 안전 잠금</b>: 카메라 픽셀 좌표(<code>image_pixel</code>)와 로봇 좌표계(<code>robot_base_mm</code>)가 분리되어 있으며 캘리브레이션 전 <code>robot_ready: false</code>로 고정됩니다.
          </div>
        </details>
      </div>

      <div style="display:flex;flex-direction:column;gap:16px">
        <div class="card">
          <h2>실시간 성능 및 연결 지표</h2>
          <div class="kpis">
            <div class="kpi"><div class="lbl">인식된 택배 수</div><div id="kpiCount" class="val" style="color:#60a5fa">0</div></div>
            <div class="kpi"><div class="lbl">카메라 표시 FPS</div><div id="kpiFps" class="val">0.0</div></div>
            <div class="kpi"><div class="lbl">AI 분석 FPS</div><div id="kpiAiFps" class="val">0.0</div></div>
            <div class="kpi"><div class="lbl">추론 시간 (ms)</div><div id="kpiMs" class="val">0.0</div></div>
            <div class="kpi"><div class="lbl">최고 Confidence</div><div id="kpiConf" class="val" style="color:var(--yellow)">0.00</div></div>
          </div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:8px" id="coordNote">
            좌표계: Camera=<code>image_pixel (px)</code> | Robot=<code>robot_base_mm (uncalibrated, robot_ready=false)</code>
          </div>
          <table>
            <thead>
              <tr><th>ID</th><th>최종 판정</th><th>운송장 판정</th><th>박스 외관 상태</th><th>모델 점수</th><th>중심 좌표 (px)</th></tr>
            </thead>
            <tbody id="detTbody">
              <tr><td colspan="6" style="color:var(--muted)">검출 대기 중</td></tr>
            </tbody>
          </table>
        </div>

        <div class="card">
          <h2>
            <span>현재 검출 상태 JSON 출력 (로봇팔 연동 규격)</span>
            <button class="btn" onclick="copyJson()" style="padding:4px 10px;font-size:12px">JSON 복사</button>
          </h2>
          <pre id="jsonOut">{}</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: PHOTO UPLOAD NORMAL / DEFECT ANALYZER -->
  <section id="secPhoto" class="hidden">
    <div class="grid-dash">
      <div class="card">
        <h2>
          <span>📸 택배 사진 정상·불량 즉시 판별 (JPG / PNG / HEIC)</span>
          <span id="photoTimePill" class="pill">대기 중</span>
        </h2>
        <div id="dropZone" class="dropzone" onclick="document.getElementById('photoInput').click()">
          <input id="photoInput" type="file" accept=".jpg,.jpeg,.png,.heic,.HEIC" style="display:none" onchange="handlePhotoFiles(this.files)">
          <div style="font-size:16px;font-weight:700;color:#93c5fd;margin-bottom:6px">여기를 클릭하거나 택배 사진을 드래그 &amp; 드롭하세요 (Ctrl+V / Cmd+V 붙여넣기 지원)</div>
          <div style="font-size:12px;color:var(--muted)">1단계 YOLO 박스 검출 + 2단계 비전-언어(OpenCLIP) 외관 분석으로 <b>정상(초록)</b> / <b>불량: 찢어짐·찌그러짐(빨강)</b> / <b>검토필요(노랑)</b>를 판별합니다.</div>
        </div>
        <div class="video-wrap" style="margin-top:14px;min-height:420px">
          <img id="photoResultImg" alt="업로드된 택배 분석 결과가 여기에 표시됩니다" style="display:none">
          <div id="photoEmptyMsg" style="color:var(--muted);font-size:14px">사진을 선택하면 바운딩 박스, 중심 좌표, 정상·불량 판정 결과가 표시됩니다.</div>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:16px">
        <div class="card">
          <h2>판별 요약 및 5클래스 세부 확률</h2>
          <div id="photoVerdictBanner" class="alert info">택배 사진을 업로드하면 정상/불량 판정 결과가 표시됩니다.</div>
          <div id="photoObjectsBox"></div>
        </div>
        <div class="card">
          <h2>업로드 사진 분석 JSON (로봇팔 연동 규격)</h2>
          <pre id="photoJsonOut">{}</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: CARDBOARD BOX AI JUDGMENT & REVIEW DASHBOARD -->
  <section id="secRev" class="hidden">
    <div class="card" style="margin-bottom:14px">
      <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between">
        <div>
          <strong style="font-size:15px">📦 골판지 상자 AI 정상·불량 판별 및 데이터 검토 대시보드</strong>
          <div style="font-size:12px;color:var(--muted);margin-top:3px">
            AI가 상자의 파손과 놓인 방향을 분석해 <b>정상(초록)</b> / <b>파손·방향 불량(빨강)</b> / <b>확인 필요(노랑)</b>를 판별합니다. 방향 판단은 실험용이며 실제 촬영 예시로 검증이 필요합니다.
          </div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <input id="boxBatchInput" type="file" accept=".jpg,.jpeg,.png,.heic,.HEIC" multiple style="display:none" onchange="uploadNewBoxes(this.files)">
          <button class="btn start" onclick="document.getElementById('boxBatchInput').click()">➕ 새 상자 사진 추가 판별 (다중 선택)</button>
          <button id="btnRunAiAll" class="btn" onclick="runAiAllBoxes()">⚡ 전체 상자 AI 재판별</button>
        </div>
      </div>
      <div id="revSummaryPills" style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px"></div>
    </div>
    <div class="card" style="margin-bottom:14px">
      <h2>실시간 카메라 판정 연동 <span id="liveReviewStatus" class="pill">대기 중</span></h2>
      <div style="font-size:12px;color:var(--muted);margin-bottom:10px">실시간에서 실제 분석한 상자 영역과 동일한 판정을 자동 표시합니다. 최근 최대 12건의 세션 기록이며 기존 141장과 별도입니다. 서버 종료 시 사라집니다.</div>
      <div style="display:flex;gap:8px;align-items:center;margin-bottom:10px">
        <button class="btn start" onclick="setReviewView('live')">실시간 검사 이력</button>
        <button class="btn" onclick="setReviewView('dataset')">기존 사진 데이터 검토</button>
      </div>
      <div id="liveReviewPanel">
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;align-items:center">
          <span id="liveReviewCounts"></span>
          <select id="liveReviewFilter" onchange="renderLiveReview()">
            <option value="all">전체 검사</option><option value="NORMAL">정상</option>
            <option value="DEFECT">불량 의심</option><option value="REVIEW">검토 필요</option><option value="ERROR">오류</option>
          </select>
          <button class="btn" onclick="clearLiveReview()">현재 검사 이력 지우기</button>
        </div>
        <div class="grid-dash" style="grid-template-columns:minmax(0,1fr) minmax(0,1.5fr)">
          <div style="max-height:58vh;overflow:auto">
            <table><thead><tr><th>검사 ID</th><th>시간</th><th>판정</th></tr></thead><tbody id="liveReviewList"></tbody></table>
          </div>
          <div id="liveReviewDetail" style="min-width:0;color:var(--muted)">왼쪽 검사 기록을 선택하면 실제 판정 사진과 근거가 표시됩니다.</div>
        </div>
      </div>
    </div>

    <div id="datasetReviewPanel" class="rev-layout hidden">
      <div class="card">
        <h2>
          <span>상자 목록 (<span id="fltCount">0</span>장)</span>
          <select id="selRevFilter" onchange="applyRevFilter()">
            <option value="all">전체 상자 보기</option>
            <option value="ai_defect">🚨 AI 불량 의심 (찌그러짐·찢어짐)</option>
            <option value="ai_normal">✅ AI 정상 상자 판정</option>
            <option value="ai_review">⚠️ AI 경계 구간 (REVIEW)</option>
            <option value="pending">미확정 (사람 확인 대기)</option>
            <option value="confirmed">사람 확정 완료</option>
            <option value="uploaded">새로 업로드한 상자</option>
            <option value="box_001">실물 ID: box_001 (43)</option>
            <option value="box_002">실물 ID: box_002 (52)</option>
            <option value="box_003">실물 ID: box_003 (46)</option>
          </select>
        </h2>
        <div id="revList" class="rev-list"></div>
      </div>

      <div class="card" style="display:flex;flex-direction:column;align-items:center">
        <div style="width:100%;display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:8px">
          <strong id="revTitle">-</strong>
          <div style="display:flex;gap:10px;align-items:center;font-size:13px">
            <label><input type="checkbox" id="chkShowBox" checked onchange="renderRevImage()"> 판별 BBox 표시</label>
            <label><input type="checkbox" id="chkRawMode" onchange="renderRevImage()"> 원본 보기(마스킹 해제)</label>
          </div>
        </div>
        <div class="video-wrap" style="width:100%;max-height:68vh">
          <img id="revImg" alt="Review Parcel" style="max-height:66vh;width:auto;max-width:100%">
        </div>
        <div style="display:flex;gap:10px;margin-top:10px">
          <button class="btn" onclick="stepRev(-1)">◀ 이전 (←)</button>
          <button class="btn" onclick="stepRev(1)">다음 (→) ▶</button>
        </div>
      </div>

      <div class="card">
        <h2>AI 정상·불량 판별 상세 &amp; 최종 확정</h2>
        <div id="candBanner" class="alert info"></div>
        <button id="btnAnalyzeSelected" class="btn" style="width:100%;margin-bottom:10px" onclick="analyzeSelected(true)">현재 사진 AI 재판별</button>
        <div id="revProbBars" style="margin-bottom:10px"></div>
        <button id="btnAcceptAi" class="btn start" style="width:100%;margin-bottom:10px" onclick="acceptAiDecision()">🤖 AI 판정 클래스로 즉시 확정 후 다음 ▶</button>
        <div style="font-size:12px;color:var(--muted);margin-bottom:6px">또는 직접 클래스 선택:</div>
        <div class="cls-grid">
          <button class="cls-btn" id="cbtn_box_normal" onclick="saveDecision('box_normal')">2: box_normal<br><small style="color:var(--muted)">정상 골판지 상자</small></button>
          <button class="cls-btn" id="cbtn_box_dent" onclick="saveDecision('box_dent')">3: box_dent<br><small style="color:var(--muted)">상자 찌그러짐</small></button>
          <button class="cls-btn" id="cbtn_box_tear" onclick="saveDecision('box_tear')">4: box_tear<br><small style="color:var(--muted)">상자 찢어짐</small></button>
          <button class="cls-btn" id="cbtn_box_wet" onclick="saveDecision('box_wet')">box_wet<br><small style="color:var(--muted)">상자 젖음</small></button>
          <button class="cls-btn" id="cbtn_box_orientation" onclick="saveDecision('box_orientation')">box_orientation<br><small style="color:var(--muted)">운송장이 윗면에 없음</small></button>
          <button class="cls-btn" id="cbtn_bag_normal" onclick="saveDecision('bag_normal')">0: bag_normal<br><small style="color:var(--muted)">정상 비닐 소포</small></button>
          <button class="cls-btn" id="cbtn_bag_tear" onclick="saveDecision('bag_tear')">1: bag_tear<br><small style="color:var(--muted)">비닐 찢어짐</small></button>
          <button class="cls-btn" id="cbtn_REVIEW" onclick="saveDecision('REVIEW')">⚠ REVIEW 유지<br><small style="color:var(--muted)">판정 보류 / 초기화</small></button>
        </div>
        <label style="font-size:12px;color:var(--muted);display:block;margin-top:8px">검토자 이름</label>
        <input id="inpReviewer" type="text" value="human_reviewer" style="width:100%;margin:4px 0 8px">
        <label style="font-size:12px;color:var(--muted);display:block">검토 메모</label>
        <textarea id="inpNotes" rows="2" style="width:100%;margin-top:4px" placeholder="모서리 눌림/찢어짐 상태 등 기록"></textarea>
        <button class="btn" style="width:100%;margin-top:8px" onclick="saveNotesOnly()">메모 저장</button>
        <div id="revMetaBox" style="margin-top:12px;font-size:12px;color:var(--muted);line-height:1.6"></div>
      </div>
    </div>
  </section>
</main>

<script>
let lastPayload = null;
let pollingStatus = false;
let allRevItems = [], filteredRev = [], revIdx = 0, revSummary = null;

function switchTab(t){
  document.getElementById('secDash').classList.toggle('hidden', t!=='dash');
  document.getElementById('secPhoto').classList.toggle('hidden', t!=='photo');
  document.getElementById('secRev').classList.toggle('hidden', t!=='rev');
  document.getElementById('tabBtnDash').classList.toggle('active', t==='dash');
  document.getElementById('tabBtnPhoto').classList.toggle('active', t==='photo');
  document.getElementById('tabBtnRev').classList.toggle('active', t==='rev');
  if(t==='rev'){ setReviewView(reviewView); pollLiveReview(); }
}

async function loadSources(){
  const res = await fetch('/api/sources');
  const data = await res.json();
  const sel = document.getElementById('selSource');
  sel.innerHTML = '';
  for(const s of data.sources){
    const opt = document.createElement('option');
    opt.value = s.spec;
    opt.textContent = s.label;
    sel.appendChild(opt);
  }
}

function attachStream(){
  const img = document.getElementById('liveImg');
  img.src = '/api/stream.mjpg?t=' + Date.now();
}

async function sendCtrl(action){
  const source = document.getElementById('selSource').value;
  const condition_mode = document.getElementById('selCondMode').value;
  const conf = parseFloat(document.getElementById('inpConf').value || '0.15');
  const mirror_camera = document.getElementById('chkMirror').checked;
  const res = await fetch('/api/control', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({action, source, conf, condition_mode, mirror_camera})
  });
  const data = await res.json();
  renderStatus(data);
  // Keep one MJPEG connection across start, pause and stop.
}

function renderStatus(d){
  lastPayload = d;
  const ms = d.model_status || {};
  const cs = d.camera_status || {};
  const mt = d.metrics || {};

  const hm = document.getElementById('hdrModel');
  if(ms.inspection_mode === 'V4_SUPERVISED'){
    const mb = ms.supervised_condition_ready ? 'ModelA+B' : 'ModelA(YOLOv8n)';
    hm.textContent = `모델: V4 ${ms.state} (${ms.device || '-'} · ${mb})`;
    hm.className = 'pill ' + (ms.state==='LOADED' ? 'ok' : 'err');
  } else {
    const st2 = ms.stage2_clip_ready === false ? ` · Stage2 ERROR` : '';
    hm.textContent = `모델: ${ms.state} (${ms.device || '-'}${st2})`;
    hm.className = 'pill ' + ((ms.state==='LOADED' && ms.stage2_clip_ready!==false) ? 'ok' : 'err');
  }

  const hc = document.getElementById('hdrCam');
  const resTxt = cs.width ? ` ${cs.width}×${cs.height}` : '';
  hc.textContent = `입력: ${cs.state || '-'}${resTxt}`;
  hc.className = 'pill ' + (cs.state==='CONNECTED' ? 'ok' : (cs.state==='CAMERA_ERROR' ? 'err' : 'warn'));

  const ls = document.getElementById('lblState');
  ls.textContent = d.stream_state;
  ls.className = 'pill ' + (d.stream_state==='RUNNING' ? 'ok' : (d.stream_state==='ERROR' ? 'err' : 'warn'));

  const errBox = document.getElementById('camErrBox');
  if(cs.error){
    errBox.classList.remove('hidden');
    errBox.innerHTML = `<b>카메라/입력 연결 오류:</b> ${cs.error}<br><small>${cs.permission_guide || ''}</small>`;
  } else {
    errBox.classList.add('hidden');
  }

  document.getElementById('kpiCount').textContent = mt.displaying_analyzed_frame ? (mt.parcel_count ?? 0) : 0;
  document.getElementById('kpiFps').textContent = (mt.fps ?? 0).toFixed(1);
  document.getElementById('kpiMs').textContent = (mt.inference_ms ?? 0).toFixed(1);
  document.getElementById('kpiAiFps').textContent = (mt.analysis_fps ?? 0).toFixed(1);
  const age = d.analysis_age_ms;
  const state = d.analysis_state || 'IDLE';
  const analysisStatus = document.getElementById('analysisStatus');
  const noParcel = state === 'RESULT' && (mt.parcel_count || 0) === 0;
  analysisStatus.textContent = mt.displaying_analyzed_frame
    ? '판정 완료 프레임 · 촬영 후 ' + ((age || 0) / 1000).toFixed(2) + '초'
    : (state === 'ERROR' ? 'AI 분석 오류 · ' + (mt.analysis_error || '모델 확인 필요') : (noParcel ? '택배 미검출 · 상자를 중앙에 가까이 비춰 주세요' : '현재 영상 · 최신 판정 대기 (' + d.stream_state + ')'));

  document.getElementById('kpiConf').textContent = (mt.displaying_analyzed_frame ? (mt.max_confidence ?? 0) : 0).toFixed(2);

  const hcm = document.getElementById('hdrCondMode');
  if(d.condition_mode === 'v4_hybrid'){
    hcm.textContent = '판별 모드: V4 외관 참고 모드 (CLIP 미검증 · 최종 판정 보류)';
    hcm.className = 'pill warn';
  } else if(d.condition_mode === 'ai_clip'){
    hcm.textContent = ms.inspection_mode === 'V4_SUPERVISED'
      ? '판별 모드: V4 지도학습 보수 모드 (미학습 외관 REVIEW 유지)'
      : '판별 모드: AI 정상·불량 실시간 분석 (초록/빨강)';
    hcm.className = 'pill warn';
  } else {
    hcm.textContent = '판별 모드: UNVERIFIED 보수 모드 (파랑/노랑)';
    hcm.className = 'pill warn';
  }

  const tb = document.getElementById('detTbody');
  if(mt.displaying_analyzed_frame && d.objects && d.objects.length){
    const conditions = [...new Set(d.objects.map(o => o.condition))];
    const names = {NORMAL:'정상', DEFECT:'불량', REVIEW:'검토 필요', UNVERIFIED:'미검증', ERROR:'오류'};
    analysisStatus.textContent = conditions.map(c => names[c] || c).join(' / ') + ' · ' + analysisStatus.textContent;
    analysisStatus.style.color = conditions.includes('DEFECT') ? '#fca5a5' : conditions.every(c => c==='NORMAL') ? '#6ee7b7' : '#facc15';
  }else{
    analysisStatus.style.color = 'var(--muted)';
  }
  if(!mt.displaying_analyzed_frame || !d.objects || !d.objects.length){
    tb.innerHTML = '<tr><td colspan="6" style="color:var(--muted)">' + (noParcel ? '검출된 택배 없음' : '최신 판정 대기 중') + '</td></tr>';
  } else {
    const lblMap = {COMPLIANT:'✅ 적합 (윗면)', NONCOMPLIANT:'🚨 부적합 (옆면)', REVIEW:'⚠️ 검토 필요'};
    const appMap = {NORMAL:'✅ 정상', DEFECT:'🚨 불량', REVIEW:'⚠️ 검토 필요'};
    const clsKo = {box_normal:'정상', box_dent:'찌그러짐', box_tear:'찢어짐', box_wet:'젖음', UNVERIFIED:'미검증'};
    tb.innerHTML = d.objects.map(o => {
      const bcls = o.condition==='NORMAL' ? 'b-done' : (o.condition==='DEFECT' ? 'b-def' : 'b-rev');
      const defTags = (o.defect_reasons && o.defect_reasons.length) ? `<br><small style="color:#fca5a5">불량유형: ${o.defect_reasons.join(', ')}</small>` : '';
      const lTxt = o.label_status ? (lblMap[o.label_status] || o.label_status) : (o.orientation || '-');
      const aTxt = o.appearance_condition ? `${o.appearance_advisory?'참고 추정 · ':''}${appMap[o.appearance_condition] || o.appearance_condition} (${clsKo[o.appearance_class] || o.appearance_class || '-'})${o.appearance_advisory?' / 외관 확정 보류':''}` : '-';
      const scTxt = `박스 ${(o.confidence*100).toFixed(0)}%` + (o.label_confidence ? ` · 라벨 ${(o.label_confidence*100).toFixed(0)}%` : '') + (o.normal_prob!=null && o.defect_prob!=null ? `<br><small>정상 ${(o.normal_prob*100).toFixed(0)}% / 불량 ${(o.defect_prob*100).toFixed(0)}%</small>` : '');
      return `
      <tr>
        <td><b>#${o.object_id}</b></td>
        <td><span class="badge-sm ${bcls}">${o.condition}</span>${defTags}</td>
        <td><b>${lTxt}</b></td>
        <td><b>${aTxt}</b></td>
        <td>${scTxt}</td>
        <td><b>(${o.center_x.toFixed(1)}, ${o.center_y.toFixed(1)})</b><br><small style="color:var(--muted)">robot_ready: false</small></td>
      </tr>`;
    }).join('');
  }
  document.getElementById('jsonOut').textContent = JSON.stringify(d, null, 2);
}

async function pollStatus(){
  if(pollingStatus) return;
  pollingStatus = true;
  try{
    const r = await fetch('/api/status', {cache:'no-store'});
    const d = await r.json();
    renderStatus(d);
  }catch(e){}finally{pollingStatus = false;}
}

function copyJson(){
  if(!lastPayload) return;
  navigator.clipboard.writeText(JSON.stringify(lastPayload, null, 2));
}

/* ---------------- Photo Normal / Defect Analyzer ---------------- */
const dz = document.getElementById('dropZone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('drag');
  if(e.dataTransfer.files && e.dataTransfer.files.length) handlePhotoFiles(e.dataTransfer.files);
});
window.addEventListener('paste', e => {
  if(e.clipboardData && e.clipboardData.files && e.clipboardData.files.length){
    switchTab('photo');
    handlePhotoFiles(e.clipboardData.files);
  }
});

async function handlePhotoFiles(files){
  const f = files[0];
  if(!f) return;
  const vb = document.getElementById('photoVerdictBanner');
  vb.className = 'alert info';
  vb.innerHTML = `<b>${f.name}</b> 분석 중... (1단계 YOLO 위치 검출 + 2단계 외관 정상·불량 판별)`;
  const buf = await f.arrayBuffer();
  const r = await fetch('/api/analyze_photo?name=' + encodeURIComponent(f.name), {
    method: 'POST',
    headers: {'Content-Type': 'application/octet-stream'},
    body: buf
  });
  const d = await r.json();
  if(d.error){
    vb.className = 'alert err';
    vb.innerHTML = `<b>오류:</b> ${d.error}`;
    return;
  }
  document.getElementById('photoTimePill').textContent = `${d.width}×${d.height} · ${d.inference_ms} ms`;
  const im = document.getElementById('photoResultImg');
  im.src = 'data:image/jpeg;base64,' + d.annotated_jpeg_b64;
  im.style.display = 'block';
  document.getElementById('photoEmptyMsg').style.display = 'none';

  const copyObj = Object.assign({}, d);
  delete copyObj.annotated_jpeg_b64;
  document.getElementById('photoJsonOut').textContent = JSON.stringify(copyObj, null, 2);

  const pStatus = d.photo_status || 'REVIEW';
  vb.removeAttribute('style');
  if(pStatus === 'ERROR'){
    vb.className = 'alert err';
    vb.innerHTML = `<b style="font-size:15px">❌ 모델/추론 오류 (ERROR)</b> — 정상으로 처리하지 않고 차단했습니다: ${d.error || 'Stage-2 오류'}`;
  } else if(pStatus === 'NO_PARCEL_DETECTED'){
    vb.className = 'alert info';
    vb.style.borderColor = '#facc15';
    vb.style.background = 'rgba(250,204,21,.15)';
    vb.style.color = '#fef08a';
    vb.innerHTML = `<b style="font-size:15px">⚠️ 검출된 택배/상자 없음 (REVIEW · 빈 배경)</b> — 택배 존재 확률 ${(d.parcel_presence_prob*100).toFixed(1)}%로 정상 판정을 차단했습니다.`;
  } else if(pStatus === 'DEFECT'){
    vb.className = 'alert err';
    vb.innerHTML = `<b style="font-size:15px">🚨 불량 감지 (DEFECT)</b> — 외관 손상 또는 운송장 위치 불량이 감지되었습니다. 사진 아래 판정 근거를 확인하세요. (실험용 보조 판별)`;
  } else if(pStatus === 'NORMAL'){
    vb.className = 'alert info';
    vb.style.borderColor = '#10b981';
    vb.style.background = 'rgba(16,185,129,.15)';
    vb.style.color = '#a7f3d0';
    vb.innerHTML = `<b style="font-size:15px">✅ 정상 택배 판정 (NORMAL)</b> — 초록색 박스 (외관 파손 징후 낮음 · 실험용 보조 판별)`;
  } else {
    vb.className = 'alert info';
    vb.style.borderColor = '#facc15';
    vb.style.background = 'rgba(250,204,21,.15)';
    vb.style.color = '#fef08a';
    vb.innerHTML = `<b style="font-size:15px">⚠️ 육안 검토 필요 (REVIEW)</b> — 노란색 박스 (정상/불량 경계 구간)`;
  }

  const labelsKo = {
    box_normal: '정상 상자 (box_normal)',
    box_dent: '불량: 상자 찌그러짐 (box_dent)',
    box_tear: '불량: 상자 찢어짐 (box_tear)',
    box_wet: '불량: 상자 젖음 (box_wet)',
    bag_normal: '정상 비닐 (bag_normal)',
    bag_tear: '불량: 비닐 찢어짐 (bag_tear)'
  };
  const lblKo = {COMPLIANT:'적합 (윗면 부착)', NONCOMPLIANT:'부적합 (옆면 부착 위반)', REVIEW:'검토 필요 (미검출/가림)'};
  const appKo = {NORMAL:'정상', DEFECT:'불량', REVIEW:'검토 필요'};
  document.getElementById('photoObjectsBox').innerHTML = d.objects.map(o => {
    const cp = o.class_probs || {};
    const bars = Object.keys(labelsKo).filter(k => cp[k] !== undefined).map(k => {
      const pct = ((cp[k] || 0) * 100).toFixed(1);
      const col = k.endsWith('normal') ? '#10b981' : '#ef4444';
      return `<div class="prob-row">
        <span style="width:185px">${labelsKo[k]}</span>
        <div class="prob-bar-bg"><div class="prob-bar-fg" style="width:${pct}%;background:${col}"></div></div>
        <b style="width:46px;text-align:right">${pct}%</b>
      </div>`;
    }).join('');
    const defList = (o.defect_reasons && o.defect_reasons.length) ? o.defect_reasons.join(', ') : '없음';
    return `<div style="background:var(--panel2);padding:12px;border-radius:10px;border:1px solid var(--border);margin-bottom:10px">
      <div style="display:flex;justify-content:space-between;margin-bottom:8px">
        <b>객체 #${o.object_id}: 최종 판정 <code>${o.condition}</code> (${o.condition_class || o.class})</b>
        <span>중심: <b>(${o.center_x}, ${o.center_y}) px</b></span>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px;line-height:1.6">
        • 운송장 판정: <b style="color:#f8fafc">${lblKo[o.label_status] || o.orientation || '확인 불가'}</b> |
          박스 외관 판정: <b style="color:#f8fafc">${appKo[o.appearance_condition] || '-'} (${o.appearance_class || '-'})</b><br>
        • 불량 유형: <b style="color:#fca5a5">${defList}</b> |
          탐지 신뢰도: 박스 <b>${((o.confidence||0)*100).toFixed(1)}%</b>${o.label_confidence ? ` · 운송장 <b>${(o.label_confidence*100).toFixed(1)}%</b>` : ''}<br>
        • 외관 점수: 정상 <b style="color:#34d399">${o.normal_prob==null?'미측정':(o.normal_prob*100).toFixed(1)+'%'}</b> / 불량 <b style="color:#fca5a5">${o.defect_prob==null?'미측정':(o.defect_prob*100).toFixed(1)+'%'}</b><br>
        • 판정 근거: ${(o.decision_reasons || []).join(' / ')}
      </div>
      ${bars}
    </div>`;
  }).join('');
}

/* ---------------- Review Tab ---------------- */
let liveReviewRevision = -1, liveReviewBusy = false, reviewBatchBusy = false;
let reviewView = 'live', liveRecords = [], selectedLiveId = null;
const reviewPending = new Set();
const reviewAutoAttempted = new Set();

function setReviewView(view){
  reviewView = view;
  document.getElementById('liveReviewPanel').classList.toggle('hidden',view!=='live');
  document.getElementById('datasetReviewPanel').classList.toggle('hidden',view!=='dataset');
  if(view==='dataset') loadReviewItems();
  else { renderLiveReview(); pollLiveReview(); }
}

const liveConditionName = c => ({NORMAL:'정상',DEFECT:'불량 의심',REVIEW:'검토 필요',ERROR:'오류'}[c] || c);
const liveConditionColor = c => c==='NORMAL' ? '#34d399' : c==='DEFECT' ? '#f87171' : '#facc15';

function selectLiveReview(id){
  selectedLiveId=id;
  renderLiveReview();
}

function renderLiveReview(){
  const filter=document.getElementById('liveReviewFilter').value;
  const rows=liveRecords.filter(r=>filter==='all'||r.condition===filter);
  const list=document.getElementById('liveReviewList');
  list.replaceChildren();
  const counts={NORMAL:0,DEFECT:0,REVIEW:0,ERROR:0};
  for(const rec of liveRecords) counts[rec.condition]=(counts[rec.condition]||0)+1;
  document.getElementById('liveReviewCounts').textContent='전체 '+liveRecords.length+' · 정상 '+counts.NORMAL+' · 불량 '+counts.DEFECT+' · 검토 '+counts.REVIEW+' · 오류 '+counts.ERROR;
  for(const rec of rows){
    const tr=document.createElement('tr');
    const td=document.createElement('td'), time=document.createElement('td'), status=document.createElement('td');
    const button=document.createElement('button');
    button.className='btn';
    button.textContent='검사 '+String(rec.id).padStart(3,'0');
    button.onclick=()=>selectLiveReview(rec.id);
    td.append(button);
    time.textContent=rec.timestamp.replace('T',' ');
    status.textContent=liveConditionName(rec.condition);
    status.style.cssText='font-weight:800;color:'+liveConditionColor(rec.condition);
    tr.style.background=rec.id===selectedLiveId?'var(--panel2)':'';
    tr.append(td,time,status);
    list.append(tr);
  }
  if(!rows.some(r=>r.id===selectedLiveId)) selectedLiveId=rows[0]?.id??null;
  const rec=rows.find(r=>r.id===selectedLiveId);
  const detail=document.getElementById('liveReviewDetail');
  detail.replaceChildren();
  if(!rec){
    detail.textContent='표시할 검사 이력이 없습니다. 카메라에서 택배를 비춰 주세요.';
    return;
  }
  const heading=document.createElement('h3');
  heading.style.color=liveConditionColor(rec.condition);
  heading.textContent='검사 '+String(rec.id).padStart(3,'0')+' — '+liveConditionName(rec.condition)+' ('+rec.condition_class+')';
  const img=document.createElement('img');
  img.src='data:image/jpeg;base64,'+rec.image_b64;
  img.alt='선택한 검사에서 실제 분석한 택배 사진';
  img.style.cssText='width:100%;max-height:48vh;object-fit:contain;background:#050811;border-radius:8px';
  const meta=document.createElement('div');
  meta.style.cssText='margin-top:10px;padding:12px;background:var(--panel2);border:1px solid var(--border);border-radius:8px;font-size:13px;line-height:1.7';
  const score=v=>v==null?'미측정':(v*100).toFixed(1)+'%';
  const compliance={COMPLIANT:'적합 (윗면 부착)',NONCOMPLIANT:'부적합 (옆면 부착 위반)',REVIEW:'검토 필요 (미검출/가림)'};
  const appearance={NORMAL:'정상',DEFECT:'불량',REVIEW:'검토 필요'};
  const defectTypes=(rec.defect_reasons&&rec.defect_reasons.length)?rec.defect_reasons.join(', '):'없음';
  const detScore=rec.detector_confidence!=null?`박스 ${(rec.detector_confidence*100).toFixed(1)}%`:'—';
  const lblScore=rec.label_confidence?` / 운송장 ${(rec.label_confidence*100).toFixed(1)}%`:'';
  meta.innerHTML=
    `• <b>검사 ID</b>: 검사 ${String(rec.id).padStart(3,'0')} &nbsp;|&nbsp; <b>검사 시간</b>: ${rec.timestamp.replace('T',' ')}<br>`+
    `• <b>최종 판정</b>: <b style="color:${liveConditionColor(rec.condition)}">${liveConditionName(rec.condition)} (${rec.condition})</b><br>`+
    `• <b>운송장 적합 여부</b>: <b>${compliance[rec.label_status]||rec.orientation||'검토 필요'}</b><br>`+
    `• <b>박스 외관 상태</b>: <b>${rec.appearance_advisory?'참고 추정 · ':''}${appearance[rec.appearance_condition]||'검토 필요'} (${rec.appearance_class||'UNVERIFIED'})${rec.appearance_advisory?' / 확정 보류':''}</b><br>`+
    `• <b>불량 유형</b>: <b style="color:#fca5a5">${defectTypes}</b><br>`+
    `• <b>모델 점수</b>: 탐지(${detScore}${lblScore}) · 외관 정상 ${score(rec.normal_prob)} / 불량 ${score(rec.defect_prob)}<br>`+
    `• <b>판정 근거</b>: ${(rec.decision_reasons||[]).join(' / ')||'상세 근거 없음'}`;
  detail.append(heading,img,meta);
}

async function clearLiveReview(){
  if(!confirm('현재 세션의 검사 이력을 지울까요? 기존 사진과 사람 확정 기록은 유지됩니다.')) return;
  const r=await fetch('/api/review/live/clear',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
  if(!r.ok){alert('검사 이력 삭제 실패');return;}
  liveReviewRevision=-1; selectedLiveId=null; await pollLiveReview();
}

async function pollLiveReview(){
  if(liveReviewBusy || reviewView!=='live' || document.getElementById('secRev').classList.contains('hidden')) return;
  liveReviewBusy=true;
  const state=document.getElementById('liveReviewStatus');
  try{
    const r=await fetch('/api/review/live?after='+liveReviewRevision,{cache:'no-store'});
    if(!r.ok) throw Error('HTTP '+r.status);
    const d=await r.json();
    if(d.records===null) return;
    liveReviewRevision=d.revision;
    liveRecords=d.records;
    state.textContent=liveRecords.length?'자동 연동 · 최근 '+liveRecords.length+'건':'실시간 판정 대기 중';
    renderLiveReview();
  }catch(e){state.textContent='실시간 기록 연결 오류: '+e.message;liveReviewRevision=-1;}
  finally{liveReviewBusy=false;}
}

async function analyzeSelected(force=false){
  const it = filteredRev[revIdx];
  if(!it || reviewBatchBusy || reviewPending.has(it.uid)) return;
  if(!force && (it.ai_condition !== 'UNANALYZED' || reviewAutoAttempted.has(it.uid))) return;
  const uid = it.uid;
  reviewAutoAttempted.add(uid);
  reviewPending.add(uid);
  const button = document.getElementById('btnAnalyzeSelected');
  button.disabled = true;
  button.textContent = 'AI 분석 중...';
  try{
    const r = await fetch('/api/review/analyze_one', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({uid,force})});
    const d = await r.json();
    if(!r.ok || !d.item) throw Error(d.error || 'HTTP '+r.status);
    const masterIdx = allRevItems.findIndex(x=>x.uid===uid);
    if(masterIdx>=0) allRevItems[masterIdx] = d.item;
    const idx = filteredRev.findIndex(x=>x.uid===uid);
    if(idx>=0) filteredRev[idx] = d.item;
    revSummary = d.summary;
    renderRevSummary();
    renderRevList();
    if(filteredRev[revIdx]?.uid===uid){
      const note = document.getElementById('inpNotes').value;
      renderCurrentRev();
      document.getElementById('inpNotes').value = note;
    }
  }catch(e){
    if(filteredRev[revIdx]?.uid===uid) document.getElementById('candBanner').textContent = 'AI 분석 실패: '+e.message;
  }finally{
    reviewPending.delete(uid);
    button.disabled = reviewPending.has(filteredRev[revIdx]?.uid);
    button.textContent = button.disabled ? 'AI 분석 중...' : '현재 사진 AI 재판별';
  }
}

setInterval(pollLiveReview, 800);
async function loadReviewItems(){
  const r = await fetch('/api/review/items');
  const d = await r.json();
  allRevItems = d.items;
  revSummary = d.summary;
  renderRevSummary();
  applyRevFilter();
}

function renderRevSummary(){
  if(!revSummary) return;
  const s = revSummary;
  const ac = s.ai_condition_counts || {};
  const c5 = s.project_wide_confirmed_5class_counts;
  document.getElementById('revSummaryPills').innerHTML = `
    <span class="pill ok">✅ AI 정상 판정: ${ac.NORMAL || 0}장</span>
    <span class="pill err">🚨 AI 불량 의심: ${ac.DEFECT || 0}장</span>
    <span class="pill warn">⚠️ AI 경계(REVIEW): ${ac.REVIEW || 0}장</span>
    <span class="pill">미분석: ${ac.UNANALYZED || 0}장 · 오류: ${ac.ERROR || 0}장</span>
    <span class="pill">사람 확정 완료: ${s.human_confirmed_count} / ${s.total_new_box_images}</span>
    <span class="pill">확정 합계 — bag_normal:${c5.bag_normal} | bag_tear:${c5.bag_tear} | box_normal:${c5.box_normal} | box_dent:${c5.box_dent} | box_tear:${c5.box_tear}</span>
  `;
}

async function runAiAllBoxes(){
  const btn = document.getElementById('btnRunAiAll');
  btn.textContent = '⏳ AI 일괄 판별 실행 중...';
  btn.disabled = true;
  if(reviewBatchBusy) return;
  reviewBatchBusy = true;
  try{
    // Request each item separately so results and counts appear incrementally.
    const targets = allRevItems.map(it=>it.uid);
    let done=0;
    for(const uid of targets){
      const r = await fetch('/api/review/analyze_one', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({uid,force:true})});
      const d = await r.json();
      if(!r.ok || !d.item) throw Error(d.error || 'HTTP '+r.status);
      const masterIdx = allRevItems.findIndex(x=>x.uid===uid);
      if(masterIdx>=0) allRevItems[masterIdx]=d.item;
      const idx = filteredRev.findIndex(x=>x.uid===uid);
      if(idx>=0) filteredRev[idx]=d.item;
      revSummary=d.summary;
      renderRevSummary();
      renderRevList();
      if(filteredRev[revIdx]?.uid===uid){
        const note=document.getElementById('inpNotes').value;
        renderCurrentRev();
        document.getElementById('inpNotes').value=note;
      }
      btn.textContent='⏳ AI 판별 '+(++done)+'/'+targets.length;
    }
    applyRevFilter();
  }catch(e){
    alert('일괄 분석 중단: '+e.message+' · 완료된 판정은 저장되었습니다.');
  }finally{
    reviewBatchBusy=false;
    btn.textContent = '⚡ 전체 상자 AI 재판별';
    btn.disabled = false;
  }
}

async function uploadNewBoxes(files){
  if(!files || !files.length) return;
  const btn = document.getElementById('btnRunAiAll');
  btn.textContent = `⏳ ${files.length}장 업로드 및 판별 중...`;
  for(const f of files){
    const buf = await f.arrayBuffer();
    await fetch('/api/review/upload_box?name=' + encodeURIComponent(f.name), {
      method:'POST', headers:{'Content-Type':'application/octet-stream'}, body:buf
    });
  }
  btn.textContent = '⚡ 전체 상자 AI 재판별';
  await loadReviewItems();
}

function applyRevFilter(){
  const f = document.getElementById('selRevFilter').value;
  filteredRev = allRevItems.filter(it => {
    if(f==='ai_defect') return it.ai_condition==='DEFECT';
    if(f==='ai_normal') return it.ai_condition==='NORMAL';
    if(f==='ai_review') return it.ai_condition==='REVIEW';
    if(f==='uploaded') return !!it.custom_upload;
    if(f==='cand_high') return it.candidate_tier==='HIGH_VISIBILITY_CANDIDATE';
    if(f==='cand_all') return it.suggested_candidate==='box_normal';
    if(f==='pending') return it.review_status==='REVIEW';
    if(f==='confirmed') return it.review_status==='HUMAN_CONFIRMED';
    if(f==='box_001' || f==='box_002' || f==='box_003') return it.parcel_id===f;
    return true;
  });
  document.getElementById('fltCount').textContent = filteredRev.length;
  revIdx = 0;
  renderRevList();
  renderCurrentRev();
}

function renderRevList(){
  const box = document.getElementById('revList');
  if(!filteredRev.length){
    box.innerHTML = `<div style="padding:18px;color:var(--muted);font-size:13px;text-align:center">
      표시할 상자 사진이 없습니다.<br>상단의 <b>[➕ 새 상자 사진 추가 판별]</b> 버튼으로 상자 사진을 올려 바로 정상·불량을 판별해 보세요!
    </div>`;
    return;
  }
  box.innerHTML = filteredRev.map((it, idx) => {
    let b = '';
    if(it.confirmed_class){
      const isDef = ['bag_tear','box_dent','box_tear','box_wet','box_orientation'].includes(it.confirmed_class);
      b = `<span class="badge-sm ${isDef?'b-def':'b-done'}">확정: ${it.confirmed_class}</span>`;
    } else if(it.ai_condition === 'UNANALYZED'){
      b = '<span class="badge-sm">미분석</span>';
    } else if(it.ai_condition === 'DEFECT'){
      b = `<span class="badge-sm b-def">🚨 불량의심: ${it.ai_class}${it.ai_class==='box_orientation' ? '' : ` (${((it.ai_defect_prob||0)*100).toFixed(0)}%)`}</span>`;
    } else if(it.ai_condition === 'NORMAL'){
      b = `<span class="badge-sm b-done">✅ 정상: ${it.ai_class} (${((it.ai_normal_prob||0)*100).toFixed(0)}%)</span>`;
    } else {
      b = `<span class="badge-sm b-rev">⚠️ REVIEW (${it.ai_class||'미분석'})</span>`;
    }
    return `<div class="rev-item ${idx===revIdx?'active':''}" onclick="selectRev(${idx})">
      <span><b>${it.uid}</b> <small style="color:var(--muted)">(${it.parcel_id})</small></span>${b}
    </div>`;
  }).join('');
}

function selectRev(idx){
  revIdx = idx;
  renderRevList();
  renderCurrentRev();
}

function stepRev(d){
  if(!filteredRev.length) return;
  revIdx = Math.max(0, Math.min(filteredRev.length - 1, revIdx + d));
  renderRevList();
  renderCurrentRev();
}

function renderRevImage(){
  if(!filteredRev.length) return;
  const it = filteredRev[revIdx];
  const mode = document.getElementById('chkRawMode').checked ? 'raw' : 'masked';
  const bx = document.getElementById('chkShowBox').checked ? '1' : '0';
  document.getElementById('revImg').src = `/api/review/image/${it.uid}?mode=${mode}&box=${bx}&t=${Date.now()}`;
}

function renderCurrentRev(){
  if(!filteredRev.length){
    document.getElementById('revTitle').textContent = '해당 필터에 상자 사진이 없습니다';
    document.getElementById('revImg').removeAttribute('src');
    document.getElementById('candBanner').className = 'alert info';
    document.getElementById('candBanner').innerHTML = '상단의 <b>[➕ 새 상자 사진 추가 판별]</b> 버튼으로 사진을 올리거나 다른 필터를 선택하세요.';
    document.getElementById('revProbBars').innerHTML = '';
    return;
  }
  const it = filteredRev[revIdx];
  document.getElementById('revTitle').textContent = `[${revIdx+1}/${filteredRev.length}] ${it.uid} — ${it.original_name} (${it.parcel_id})`;
  const cb = document.getElementById('candBanner');
  if(it.ai_condition === 'UNANALYZED'){
    cb.className = 'alert info';
    cb.style.borderColor = '#64748b';
    cb.style.background = '';
    cb.style.color = '';
    cb.textContent = 'AI 미분석 — 선택한 사진을 자동 분석합니다.';
  } else if(it.ai_condition === 'DEFECT'){
    cb.className = 'alert err';
    cb.style.borderColor = '#ef4444';
    cb.style.background = 'rgba(239,68,68,.16)';
    cb.style.color = '#fecaca';
    cb.innerHTML = `<b>🚨 AI 판정: 불량 의심 (<code>${it.ai_class}</code>${it.ai_class==='box_orientation' ? '' : ` · 파손 ${(it.ai_defect_prob*100).toFixed(1)}%`})</b><br>${it.candidate_reason}`;
  } else if(it.ai_condition === 'NORMAL'){
    cb.className = 'alert info';
    cb.style.borderColor = '#10b981';
    cb.style.background = 'rgba(16,185,129,.15)';
    cb.style.color = '#a7f3d0';
    cb.innerHTML = `<b>✅ AI 판정: 정상 상자 (<code>${it.ai_class}</code> · 정상 ${(it.ai_normal_prob*100).toFixed(1)}%)</b><br>${it.candidate_reason}`;
  } else {
    cb.className = 'alert info';
    cb.style.borderColor = '#facc15';
    cb.style.background = 'rgba(250,204,21,.12)';
    cb.style.color = '#fef08a';
    cb.innerHTML = `<b>⚠️ AI 판정: 경계 구간 (${it.ai_condition} · 후보 <code>${it.ai_class || it.suggested_candidate}</code>)</b><br>${it.candidate_reason}`;
  }

  const cp = it.ai_class_probs || {};
  const labelsKo = {
    box_normal: '정상 상자 (box_normal)',
    box_dent: '불량: 상자 찌그러짐 (box_dent)',
    box_tear: '불량: 상자 찢어짐 (box_tear)',
    box_wet: '불량: 상자 젖음 (box_wet)',
    bag_normal: '정상 비닐 (bag_normal)',
    bag_tear: '불량: 비닐 찢어짐 (bag_tear)'
  };
  document.getElementById('revProbBars').innerHTML = Object.keys(labelsKo).map(k => {
    const pct = ((cp[k] || 0) * 100).toFixed(1);
    const col = k.endsWith('normal') ? '#10b981' : '#ef4444';
    return `<div class="prob-row">
      <span style="width:175px">${labelsKo[k]}</span>
      <div class="prob-bar-bg"><div class="prob-bar-fg" style="width:${pct}%;background:${col}"></div></div>
      <b style="width:44px;text-align:right">${it.ai_condition === 'UNANALYZED' || cp[k]==null ? '—' : pct + '%'} </b>
    </div>`;
  }).join('');

  const recCls = (it.ai_condition === 'NORMAL' || it.ai_condition === 'DEFECT') ? it.ai_class : 'REVIEW';
  document.getElementById('btnAcceptAi').textContent = `🤖 AI 판정(${recCls})으로 즉시 확정 후 다음 ▶`;
  document.getElementById('inpNotes').value = it.notes || '';

  for(const k of ['box_normal','box_dent','box_tear','box_wet','box_orientation','bag_normal','bag_tear','REVIEW']){
    const btn = document.getElementById('cbtn_' + k);
    btn.classList.toggle('rec', recCls === k && !it.confirmed_class);
    const active = (k==='REVIEW' && !it.confirmed_class) || (it.confirmed_class === k);
    btn.classList.toggle('selected', active);
  }
  document.getElementById('revMetaBox').innerHTML = `
    • 사람 확정 상태: <b>${it.review_status}</b> (확정값: <code>${it.confirmed_class || '미확정'}</code>)<br>
    • AI 외관 점수: 정상 <b>${it.ai_normal_prob!==null?((it.ai_normal_prob*100).toFixed(1)+'%'):'-'}</b> / 파손 <b>${it.ai_defect_prob!==null?((it.ai_defect_prob*100).toFixed(1)+'%'):'-'}</b> | 방향: <b>${it.ai_orientation || 'unknown'}</b><br>
    • 마스킹 중첩률: ${(it.mask_overlap_ratio*100).toFixed(1)}% | 선명도(Blur): ${it.blur_score.toFixed(1)}<br>
    • AI 판정 근거: <span id="reviewReasons"></span>
  `;
  const lbl={COMPLIANT:'적합',NONCOMPLIANT:'부적합',REVIEW:'검토 필요'};
  const body={NORMAL:'정상',DEFECT:'불량',REVIEW:'검토 필요'};
  document.getElementById('reviewReasons').textContent=(it.label_status ? '운송장 '+(lbl[it.label_status]||it.label_status)+' / 박스 '+(body[it.appearance_condition]||'미확인')+' '+(it.appearance_class||'')+' · ' : '')+(it.decision_reasons || []).join(' / ');
  renderRevImage();
  const analyzeBtn=document.getElementById('btnAnalyzeSelected');
  analyzeBtn.disabled=reviewPending.has(it.uid);
  analyzeBtn.textContent=analyzeBtn.disabled ? 'AI 분석 중...' : '현재 사진 AI 재판별';
  document.getElementById('btnAcceptAi').disabled = !!it.label_status || !['NORMAL','DEFECT'].includes(it.ai_condition);
  if(it.label_status) document.getElementById('btnAcceptAi').textContent = '지도학습 정답은 육안 확인 후 직접 선택';
  analyzeSelected(false);
}

async function acceptAiDecision(){
  if(!filteredRev.length) return;
  const it = filteredRev[revIdx];
  if(it.label_status || !['NORMAL','DEFECT'].includes(it.ai_condition)) return;
  const cls = (it.ai_condition === 'NORMAL' || it.ai_condition === 'DEFECT') ? it.ai_class : 'REVIEW';
  await saveDecision(cls);
  if(revIdx < filteredRev.length - 1) stepRev(1);
}

async function saveDecision(cls){
  if(!filteredRev.length) return;
  const it = filteredRev[revIdx];
  const reviewer = document.getElementById('inpReviewer').value || 'human';
  const notes = document.getElementById('inpNotes').value || '';
  const r = await fetch('/api/review/decide', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({uid: it.uid, selected_class: cls, reviewer, notes})
  });
  const d = await r.json();
  const masterIdx = allRevItems.findIndex(x => x.uid === it.uid);
  if(masterIdx >= 0) allRevItems[masterIdx] = d.item;
  filteredRev[revIdx] = d.item;
  revSummary = d.summary;
  renderRevSummary();
  renderRevList();
  renderCurrentRev();
}

async function saveNotesOnly(){
  if(!filteredRev.length) return;
  const it = filteredRev[revIdx];
  await saveDecision(it.confirmed_class || 'REVIEW');
}

window.addEventListener('keydown', e => {
  if(document.getElementById('secRev').classList.contains('hidden')) return;
  if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)) return;
  if(e.key === 'ArrowRight') stepRev(1);
  else if(e.key === 'ArrowLeft') stepRev(-1);
});

(async function init(){
  await loadSources();
  await pollStatus();
  attachStream();
  setInterval(pollStatus, 350);
})();
</script>
</body>
</html>
"""


def build_sources_list() -> list[dict]:
    import platform
    cam_lbl = "📷 MacBook 내장 카메라 (Camera 0 - 실시간)" if platform.system() == "Darwin" else "📷 기본 내장/USB 웹캠 (Camera 0 - 실시간)"
    sources = [
        {"spec": "camera:0", "label": cam_lbl},
    ]
    mp_vid = V3_DIR / "runs" / "multiparcel_test" / "multiparcel_stream.mp4"
    if mp_vid.is_file():
        sources.append({"spec": f"video:{mp_vid}", "label": "📦📦 다중 택배 동시 인식 검증 스트림 (2~3개 동시)"})
    v1_vid = ROOT / "raw_data" / "videos" / "bag_normal" / "IMG_8218.mp4"
    if v1_vid.is_file():
        sources.append({"spec": f"video:{v1_vid}", "label": "🎞 샘플 비닐 소포 영상 (IMG_8218.mp4)"})
    sources.append({"spec": "camera:99", "label": "⚠️ 카메라 연결 실패 시뮬레이션 (Camera 99)"})
    return sources


def make_handler(controller: RealtimeStreamController, review_store: BoxReviewStore):
    class V3Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: dict, code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send_bytes(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/api/status":
                self._send_json(controller.get_payload())
            elif u.path == "/api/sources":
                self._send_json({"sources": build_sources_list()})
            elif u.path == "/api/frame.jpg":
                self._send_bytes(controller.latest_jpeg, "image/jpeg")
            elif u.path == "/api/analysis.jpg":
                self._send_bytes(controller.analysis_jpeg, "image/jpeg")
            elif u.path == "/api/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    previous = None
                    last_sent = 0.0
                    while True:
                        jpg = controller.latest_jpeg
                        if jpg is previous and time.monotonic() - last_sent < 1.0:
                            time.sleep(0.02)
                            continue
                        previous = jpg
                        last_sent = time.monotonic()
                        hdr = (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                        )
                        self.wfile.write(hdr + jpg + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.025)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    return
            elif u.path == "/api/review/live":
                q = parse_qs(u.query)
                try:
                    after = int(q.get("after", ["-1"])[0])
                except ValueError:
                    after = -1
                self._send_json(controller.get_live_review(after))
            elif u.path == "/api/review/items":
                self._send_json({"summary": review_store.summary(), "items": review_store.items})
            elif u.path.startswith("/api/review/image/"):
                uid = u.path.rsplit("/", 1)[-1]
                q = parse_qs(u.query)
                mode = q.get("mode", ["masked"])[0]
                draw_box = q.get("box", ["1"])[0] == "1"
                it = next((x for x in review_store.items if x["uid"] == uid), None)
                if it and it.get("custom_upload"):
                    img_p = UPLOADED_BOXES_DIR / f"{uid}.jpg"
                else:
                    folder = "converted" if mode == "raw" else "masked"
                    img_p = V2_DIR / folder / f"{uid}.jpg"
                if not img_p.is_file():
                    self.send_error(404)
                    return
                img = imread_safe(img_p)
                if img is None:
                    self.send_error(500)
                    return
                if draw_box and it:
                    x1, y1, x2, y2 = (int(round(v)) for v in it["bbox_xyxy"])
                    # 사람 확정 클래스 또는 AI 판정 상태에 따라 초록(정상) / 빨강(불량) / 노랑(REVIEW) 박스 색상 적용
                    eff_cls = it["confirmed_class"] or it.get("ai_class") or ""
                    eff_cond = (
                        ("DEFECT" if eff_cls in DEFECT_CLASSES else "NORMAL")
                        if it["confirmed_class"]
                        else it.get("ai_condition", "REVIEW")
                    )
                    b_col = GREEN if eff_cond == "NORMAL" else (RED if eff_cond == "DEFECT" else YELLOW)
                    cv2.rectangle(img, (x1, y1), (x2, y2), b_col, 5)
                    for reg in it.get("analyzed_regions") or []:
                        if reg.get("status") in ("NORMAL_REGION", "UNCERTAIN"):
                            ax, ay, bx, by = (int(round(v)) for v in reg["bbox"])
                            cv2.rectangle(img, (ax, ay), (bx, by), GREEN if reg["status"] == "NORMAL_REGION" else YELLOW, 1)
                    for reg in it.get("damage_regions") or []:
                        ax, ay, bx, by = (int(round(v)) for v in reg["bbox"])
                        cv2.rectangle(img, (ax, ay), (bx, by), RED, 3)
                    n_p = int(round((it.get("ai_normal_prob") or 0.0) * 100))
                    d_p = int(round((it.get("ai_defect_prob") or 0.0) * 100))
                    tag = f"{uid} | AI:{eff_cond}({eff_cls} N:{n_p}%/D:{d_p}%) | Confirmed:{it['confirmed_class'] or 'PENDING'}"
                    cv2.rectangle(img, (x1, max(0, y1 - 38)), (min(img.shape[1], x1 + 780), y1), b_col, -1)
                    fg_col = (0, 0, 0) if eff_cond == "REVIEW" else (255, 255, 255)
                    cv2.putText(img, tag, (x1 + 8, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, fg_col, 2, cv2.LINE_AA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                self._send_bytes(buf.tobytes() if ok else b"", "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            u = urlparse(self.path)
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length) if length else b""
            if u.path == "/api/analyze_photo":
                q = parse_qs(u.query)
                fname = q.get("name", ["upload.jpg"])[0]
                try:
                    res = controller.engine.analyze_photo_bytes(raw_body, filename=fname)
                    self._send_json(res)
                except Exception as e:
                    self._send_json({"error": f"{e.__class__.__name__}: {e}"}, 400)
                return
            if u.path == "/api/review/upload_box":
                q = parse_qs(u.query)
                fname = q.get("name", ["box_upload.jpg"])[0]
                try:
                    added = review_store.add_uploaded_box_photo(raw_body, filename=fname)
                    self._send_json({"item": added, "summary": review_store.summary()})
                except Exception as e:
                    self._send_json({"error": f"{e.__class__.__name__}: {e}"}, 400)
                return

            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            if u.path == "/api/review/live/clear":
                controller.clear_live_review()
                self._send_json({"ok": True})
                return
            if u.path == "/api/review/analyze_one":
                try:
                    item = review_store.analyze_review_item(str(body["uid"]), force=bool(body.get("force", False)))
                    self._send_json({"item": item, "summary": review_store.summary()})
                except Exception as e:
                    self._send_json({"error": str(e)}, 400)
                return
            if u.path == "/api/review/run_ai_all":
                try:
                    sm = review_store.run_ai_judgment_all(force=bool(body.get("force", False)))
                    self._send_json({"summary": sm, "items": review_store.items})
                except Exception as e:
                    self._send_json({"error": f"{e.__class__.__name__}: {e}"}, 400)
                return
            if u.path == "/api/control":
                act = body.get("action")
                if act == "start":
                    payload = controller.start(
                        source_spec=body.get("source"),
                        conf=body.get("conf"),
                        condition_mode=body.get("condition_mode"),
                        mirror_camera=body.get("mirror_camera"),
                    )
                elif act == "pause":
                    payload = controller.pause()
                elif act == "stop":
                    payload = controller.stop()
                else:
                    self._send_json({"error": f"Unknown action: {act}"}, 400)
                    return
                self._send_json(payload)
            elif u.path == "/api/review/decide":
                try:
                    updated = review_store.update_decision(
                        uid=body["uid"],
                        selected_class=body.get("selected_class"),
                        reviewer=body.get("reviewer", "human"),
                        notes=body.get("notes", ""),
                    )
                    self._send_json({"item": updated, "summary": review_store.summary()})
                except Exception as e:
                    self._send_json({"error": str(e)}, 400)
            else:
                self.send_error(404)

    return V3Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--autostart", default="camera:0", help="초기 자동 시작 소스 (끄려면 none)")
    ap.add_argument("--open-browser", action="store_true", help="서버 준비 완료 직후 기본 브라우저 자동 실행")
    args = ap.parse_args()

    engine = ParcelDetectorEngine(weights=args.weights, device=args.device)
    if engine.supervised is None:
        engine._ensure_condition_analyzer()
    controller = RealtimeStreamController(engine)
    review_store = BoxReviewStore(engine=engine)
    # Batch inspection is explicit in the review tab; never block camera startup on 141 photos.

    if args.autostart and args.autostart.lower() != "none":
        controller.start(source_spec=args.autostart)

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(controller, review_store))
    url = f"http://{args.host}:{args.port}"
    print(
        f"ParcelVision V3 Web Dashboard running at {url} "
        f"(stage1={engine.model_status['state']}, stage2_clip={engine.model_status.get('stage2_clip_ready')}, "
        f"device={engine.device}, stream={controller.state})",
        flush=True,
    )
    if args.open_browser:
        import webbrowser
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
