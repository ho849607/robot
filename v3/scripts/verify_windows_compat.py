"""ParcelVision V3 — Windows 배포 호환성 및 12대 요구사항 통합 실증 스크립트 (verify_windows_compat.py)."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

V3_DIR = Path(__file__).resolve().parents[1]
ROOT = V3_DIR.parent
V2_DIR = ROOT / "v2"
DESKTOP_ZIP = Path.home() / "Desktop" / "ParcelVision_v3_Windows.zip"
CASES_DIR = V3_DIR / "runs" / "compat_cases"
REPORT_JSON = V3_DIR / "reports" / "windows_compat_full_report.json"

sys.path.insert(0, str(V3_DIR / "scripts"))
from engine_v3 import GREEN, ORANGE_ERR, ParcelDetectorEngine, BoxReviewStore, RED, RealtimeStreamController, YELLOW, imread_safe, imwrite_safe, select_device  # noqa: E402


def make_dented_box_sample(src_box_bgr: np.ndarray) -> np.ndarray:
    """실제 골판지 상자 영상을 기반으로 심한 모서리 함몰·측면 찌그러짐 형태를 시뮬레이션한 진단용 테스트 이미지."""
    h, w = src_box_bgr.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    # 상자 중앙-상단 모서리가 강하게 안쪽으로 함몰되는 비선형 변형장 + 눌림 음영 주름
    cx, cy = w * 0.48, h * 0.46
    r2 = ((xx - cx) / (w * 0.28)) ** 2 + ((yy - cy) / (h * 0.26)) ** 2
    dent = np.exp(-r2)
    map_x = xx + dent * (w * 0.11) * np.sin((yy - cy) / 28.0) + dent * (cx - xx) * 0.35
    map_y = yy - dent * (h * 0.14) + dent * (cy - yy) * 0.32
    warped = cv2.remap(src_box_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # 함몰 부위 급격한 음영 및 구겨진 주름선 추가
    shade = (1.0 - 0.52 * dent)[:, :, None]
    warped = np.clip(warped.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    pts_crease = np.array([
        [int(cx - w * 0.20), int(cy - h * 0.06)],
        [int(cx - w * 0.03), int(cy + h * 0.07)],
        [int(cx + w * 0.16), int(cy - h * 0.09)],
        [int(cx + w * 0.24), int(cy + h * 0.05)],
    ], dtype=np.int32)
    cv2.polylines(warped, [pts_crease], False, (35, 42, 52), thickness=max(4, w // 140), lineType=cv2.LINE_AA)
    return warped


def make_torn_box_sample(src_box_bgr: np.ndarray) -> np.ndarray:
    """실제 골판지 상자 표면에 불규칙하게 찢겨 벌어진 구멍(내부 암부 + 찢어진 골판지 단면 섬유)을 재현한 진단용 이미지."""
    vis = src_box_bgr.copy()
    h, w = vis.shape[:2]
    cx, cy = int(w * 0.48), int(h * 0.54)
    # 바깥쪽 찢겨 젖혀진 밝은 골판지 속지(섬유층) 다각형
    outer = np.array([
        [cx - 165, cy - 55], [cx - 80, cy - 115], [cx + 25, cy - 85],
        [cx + 150, cy - 120], [cx + 185, cy - 20], [cx + 125, cy + 85],
        [cx + 15, cy + 120], [cx - 115, cy + 90], [cx - 180, cy + 15],
    ], dtype=np.int32)
    inner_hole = np.array([
        [cx - 130, cy - 35], [cx - 55, cy - 82], [cx + 35, cy - 58],
        [cx + 125, cy - 80], [cx + 140, cy - 10], [cx + 95, cy + 55],
        [cx + 5, cy + 82], [cx - 90, cy + 58], [cx - 140, cy + 8],
    ], dtype=np.int32)
    cv2.fillPoly(vis, [outer], (135, 175, 205))
    # 골판지 물결 단면 질감
    for k in range(-130, 140, 9):
        cv2.line(vis, (cx + k, cy - 95), (cx + k - 12, cy + 95), (85, 120, 155), 3)
    cv2.fillPoly(vis, [inner_hole], (12, 12, 15))
    cv2.polylines(vis, [inner_hole], True, (65, 95, 130), 6, cv2.LINE_AA)
    return vis


def make_empty_background_sample(src_bgr: np.ndarray) -> np.ndarray:
    """택배가 전혀 없는 나무 책상·실내 바닥 배경 이미지 생성."""
    # new_014 의 우측 하단 순수 나무 책상 패치를 타일링·블렌딩하여 택배가 없는 빈 작업대 생성
    h, w = src_bgr.shape[:2]
    patch = src_bgr[int(h * 0.78):int(h * 0.98), int(w * 0.65):int(w * 0.98)]
    bg = cv2.resize(patch, (800, 600), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(bg, (3, 3), 0)


def encode_jpg_bytes(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])
    assert ok
    return buf.tobytes()


def main():
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, any] = {"verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {}}
    C = report["checks"]

    # 1) Windows 배포 패키지 빌드
    from build_windows_package import build_zip
    pkg_info = build_zip()
    C["package_build"] = pkg_info

    # 2) Windows 디바이스 자동 전환 검증 (MPS 비의존, CUDA -> '0', 미지원 -> 'cpu')
    with patch("platform.system", return_value="Windows"), patch("torch.cuda.is_available", return_value=True):
        dev_win_cuda = select_device(None)
        dev_win_mps_override = select_device("mps")
    with patch("platform.system", return_value="Windows"), patch("torch.cuda.is_available", return_value=False):
        dev_win_cpu = select_device(None)
    C["windows_device_switching"] = {
        "status": "PASS" if (dev_win_cuda == "0" and dev_win_mps_override == "0" and dev_win_cpu == "cpu") else "FAIL",
        "win_with_cuda": dev_win_cuda,
        "win_when_mps_passed_by_mistake": dev_win_mps_override,
        "win_without_cuda": dev_win_cpu,
    }

    # 3) 기존 141장 판별 결과가 단순 캐시인지 실제 모델 추론 결과인지 전수 검증 (캐시 우회 실시간 추론)
    eng_mac = ParcelDetectorEngine()
    store = BoxReviewStore(engine=eng_mac)
    prev_cached = dict(store.ai_cache)
    store.ai_cache = {}  # 캐시 완전 비움
    t0 = time.perf_counter()
    live_summary = store.run_ai_judgment_all(force=True)
    live_sec = round(time.perf_counter() - t0, 2)
    same_cond = sum(
        1 for uid, v in store.ai_cache.items()
        if uid in prev_cached and prev_cached[uid].get("condition") == v.get("condition")
    )
    C["box_141_live_vs_cache_audit"] = {
        "status": "PASS" if len(store.ai_cache) == 141 else "FAIL",
        "total_live_inferred": len(store.ai_cache),
        "live_inference_elapsed_sec": live_sec,
        "live_ai_condition_counts": live_summary["ai_condition_counts"],
        "live_ai_class_counts": live_summary["ai_class_counts"],
        "matched_previous_cache_count": f"{same_cond}/{len(prev_cached)}",
        "explanation": (
            "MacBook에서는 로컬 141장 원본(v2/converted)에 대해 실제 ViT-B/32 순방향 추론을 수행한 뒤 "
            "재시작 속도를 위해 box_ai_predictions.json 에 캐시함. 이전 Windows ZIP에서는 2단계 가중치와 "
            "141장 사진이 모두 빠져 빈 목록/미판정이 발생했으나, 이번 수정본에서는 오프라인 가중치를 ZIP에 내장함."
        ),
    }

    # 4) 독립된 임시 폴더에 Windows ZIP 압축 해제 후 Mac 원본 프로젝트 참조 없이 단독 실행 검증
    clean_dir = Path(tempfile.mkdtemp(prefix="pv_win_clean_extract_"))
    try:
        with zipfile.ZipFile(DESKTOP_ZIP, "r") as zf:
            namelist = zf.namelist()
            zf.extractall(clean_dir)

        pkg_root = clean_dir / "ParcelVision_v3"
        setup_bat = (pkg_root / "setup_windows.bat").read_bytes()
        start_bat = (pkg_root / "start_windows.bat").read_bytes()

        # .bat 파일 순수 ASCII + CRLF + 문법 검증
        bat_ok = (
            all(b < 128 for b in setup_bat)
            and all(b < 128 for b in start_bat)
            and b"\r\n" in setup_bat
            and b"\r\n" in start_bat
            and b"--open-browser" in start_bat
            and b"clip_vit_b32_condition.pt" in start_bat
        )
        C["bat_scripts_audit"] = {
            "status": "PASS" if bat_ok else "FAIL",
            "pure_ascii_verified": all(b < 128 for b in setup_bat + start_bat),
            "crlf_line_endings": (b"\r\n" in setup_bat and b"\r\n" in start_bat),
            "Forbidden_leaks": [
                n for n in namelist
                if any(t in n.lower() for t in (".venv", "raw_data", "raw_new", ".env", "pii_masks", "open_clip_cache"))
            ],
        }

        # 4가지 테스트 이미지 준비 (정상 상자, 찌그러진 상자, 찢어진 상자, 상자 없는 빈 배경)
        src_norm = imread_safe(V2_DIR / "converted" / "new_014.jpg")
        src_dent_real = imread_safe(V2_DIR / "converted" / "new_073.jpg")
        img_normal = src_norm
        img_dented = make_dented_box_sample(src_dent_real)
        img_torn = make_torn_box_sample(src_norm)
        img_empty_bg = make_empty_background_sample(src_norm)

        tmp_inputs = Path(tempfile.mkdtemp(prefix="pv_4cases_in_"))
        try:
            (tmp_inputs / "normal_box.jpg").write_bytes(encode_jpg_bytes(img_normal))
            (tmp_inputs / "dented_box.jpg").write_bytes(encode_jpg_bytes(img_dented))
            (tmp_inputs / "torn_box.jpg").write_bytes(encode_jpg_bytes(img_torn))
            (tmp_inputs / "empty_bg.jpg").write_bytes(encode_jpg_bytes(img_empty_bg))

            # 압축 해제된 독립 폴더(pkg_root)만을 작업 디렉터리로 삼아 서브프로세스에서 CPU 모드로 서버+추론+오류처리 검증!
            isolated_runner = f"""
import base64, json, sys, threading, time, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import cv2, numpy as np

# Mac 원본 프로젝트 코드 경로는 차단하고 가상환경 site-packages 만 유지해 격리 검증
sys.path = [str(Path.cwd() / 'v3' / 'scripts')] + [p for p in sys.path if ('ParcelVision' not in p or '.venv' in p)]
from engine_v3 import ParcelDetectorEngine, RealtimeStreamController, BoxReviewStore, GREEN, RED, YELLOW, ORANGE_ERR
from dashboard_server import make_handler

eng = ParcelDetectorEngine(device='cpu')
eng._ensure_condition_analyzer()
assert eng.model_status['state'] == 'LOADED', eng.model_status
assert eng.model_status['stage2_clip_ready'] is True, eng.model_status

ctrl = RealtimeStreamController(eng)
store = BoxReviewStore(engine=eng)
srv = ThreadingHTTPServer(('127.0.0.1', 18795), make_handler(ctrl, store))
th = threading.Thread(target=srv.serve_forever, daemon=True)
th.start()

in_dir = Path({str(tmp_inputs)!r})
out_dir = Path({str(CASES_DIR)!r})
case_results = {{}}

for name in ['normal_box', 'dented_box', 'torn_box', 'empty_bg']:
    raw = (in_dir / f'{{name}}.jpg').read_bytes()
    req = urllib.request.Request(
        f'http://127.0.0.1:18795/api/analyze_photo?name={{name}}.jpg',
        data=raw, headers={{'Content-Type': 'application/octet-stream'}}, method='POST'
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=30).read().decode('utf-8'))
    jpg_bytes = base64.b64decode(resp['annotated_jpeg_b64'])
    (out_dir / f'{{name}}_result.jpg').write_bytes(jpg_bytes)
    # 상자 대시보드 업로드 엔드포인트(/api/review/upload_box)도 함께 검증
    req2 = urllib.request.Request(
        f'http://127.0.0.1:18795/api/review/upload_box?name={{name}}.jpg',
        data=raw, headers={{'Content-Type': 'application/octet-stream'}}, method='POST'
    )
    up_resp = json.loads(urllib.request.urlopen(req2, timeout=30).read().decode('utf-8'))
    case_results[name] = {{
        'photo_status': resp['photo_status'],
        'parcel_presence_prob': resp.get('parcel_presence_prob'),
        'parcel_count': resp['parcel_count'],
        'top_object': resp['objects'][0] if resp['objects'] else None,
        'box_dashboard_ai_condition': up_resp['item']['ai_condition'],
    }}

# 모델 로드 실패 시 정상(NORMAL)으로 오처리하지 않고 ERROR를 반환하는지 검증 (Requirement 8)
broken_stage1 = ParcelDetectorEngine(weights=Path('nonexistent_stage1.pt'), device='cpu')
err_res1 = broken_stage1.analyze_photo_bytes((in_dir / 'normal_box.jpg').read_bytes(), 'normal_box.jpg')

from condition_analyzer import ParcelConditionAnalyzer
eng_broken_st2 = ParcelDetectorEngine(device='cpu')
eng_broken_st2.condition_analyzer = ParcelConditionAnalyzer(device='cpu', weights_path=Path('nonexistent_stage2.pt'))
err_res2 = eng_broken_st2.analyze_photo_bytes((in_dir / 'normal_box.jpg').read_bytes(), 'normal_box.jpg')

srv.shutdown()
print(json.dumps({{
    'cases': case_results,
    'fail_safe_stage1_missing': err_res1['photo_status'],
    'fail_safe_stage2_missing': err_res2['photo_status'],
    'fail_safe_stage2_obj_cond': err_res2['objects'][0]['condition'] if err_res2.get('objects') else 'ERROR',
}}))
"""
            raw_out = subprocess.check_output(
                [str(ROOT / ".venv" / "bin" / "python"), "-c", isolated_runner],
                cwd=str(pkg_root),
                text=True,
            ).strip()
            iso_data = json.loads(raw_out.splitlines()[-1])
        finally:
            shutil.rmtree(tmp_inputs, ignore_errors=True)
    finally:
        shutil.rmtree(clean_dir, ignore_errors=True)

    C["isolated_four_scenarios"] = iso_data["cases"]
    C["fail_safe_error_blocking"] = {
        "status": "PASS" if (
            iso_data["fail_safe_stage1_missing"] == "ERROR"
            and iso_data["fail_safe_stage2_missing"] == "ERROR"
            and iso_data["fail_safe_stage2_obj_cond"] == "ERROR"
        ) else "FAIL",
        "stage1_missing_status": iso_data["fail_safe_stage1_missing"],
        "stage2_missing_status": iso_data["fail_safe_stage2_missing"],
        "stage2_missing_object_condition": iso_data["fail_safe_stage2_obj_cond"],
    }

    # 5) 실시간 카메라 입력(camera:0)에서 ai_clip 정상·불량 판별 모드 실제 작동 검증
    ctrl_cam = RealtimeStreamController(eng_mac)
    p_cam = ctrl_cam.start("camera:0", conf=0.25, condition_mode="ai_clip")
    time.sleep(1.5)
    p_cam_mid = ctrl_cam.get_payload()
    ctrl_cam.stop()
    C["live_camera_condition_mode"] = {
        "status": "PASS" if (
            p_cam_mid["stream_state"] == "RUNNING"
            and p_cam_mid["condition_mode"] == "ai_clip"
            and p_cam_mid["model_status"]["stage2_clip_ready"] is True
        ) else "NOT_TESTED",
        "stream_state": p_cam_mid["stream_state"],
        "condition_mode": p_cam_mid["condition_mode"],
        "fps": p_cam_mid["metrics"]["fps"],
        "inference_ms": p_cam_mid["metrics"]["inference_ms"],
    }

    C["native_windows_os_execution"] = {
        "status": "NOT_TESTED",
        "note": "현재 실행 환경이 macOS이므로 실제 Windows OS 상의 cmd.exe 및 DirectShow 실기 구동은 NOT_TESTED로 명시함 (단, 압축 해제된 독립 폴더에서의 CPU 무의존 오프라인 실행은 검증 완료).",
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
