"""Windows 배포 패키지 빌더 (build_windows_package.py).

특징:
  1. 1단계 YOLO 가중치(v2/models/parcel_detector_experimental_best.pt)와
     2단계 오프라인 외관 판별 가중치(v3/models/clip_vit_b32_condition.pt)를 모두 ZIP에 내장하여
     팀원의 Windows 노트북에서 추가 모델 다운로드·HuggingFace 심볼릭 링크 없이 100% 오프라인 동작 보장.
  2. setup_windows.bat 및 start_windows.bat 를 100% 순수 ASCII(CRLF)로 작성하여
     한국어 Windows(CP949) cmd.exe 파서 오류를 원천 차단.
  3. .venv, 개인정보, 원본 사진/동영상, 캐시/학습 로그 일절 제외.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

V3_DIR = Path(__file__).resolve().parents[1]
ROOT = V3_DIR.parent
DESKTOP_ZIP = Path.home() / "Desktop" / "ParcelVision_v3_Windows.zip"
REPORT_PATH = V3_DIR / "reports" / "windows_package_verification.json"

# open-clip-torch / huggingface_hub 불필요 (순수 PyTorch 내장 모델 사용)
REQUIREMENTS_DIST = """torch>=2.2
torchvision>=0.17
ultralytics>=8.3.0
opencv-python>=4.8
numpy>=1.24,<3
Pillow>=10.0
pillow-heif>=0.16
PyYAML>=6.0
"""

# cmd.exe CP949 파싱 오류 방지를 위해 배치 파일은 100% 순수 ASCII만 사용
SETUP_WINDOWS_BAT = r"""@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ================================================================
echo   ParcelVision AI V3 - Windows Setup (setup_windows.bat)
echo ================================================================

set "PY_CMD="
where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
)

if "%PY_CMD%"=="" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.10+ was not found in PATH.
    echo Please install Python 3.11 from https://www.python.org/downloads/
    echo and check "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

echo [1/4] Detected Python:
%PY_CMD% --version

if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creating virtual environment (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/4] Reusing existing .venv virtual environment.
)

echo [3/4] Upgrading pip and checking NVIDIA CUDA availability...
".venv\Scripts\python.exe" -m pip install --upgrade pip

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    echo       NVIDIA GPU detected. Attempting CUDA PyTorch install...
    ".venv\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo       [INFO] CUDA wheel unavailable for this Python version; falling back to CPU PyTorch.
    )
)

echo [4/4] Installing required packages from requirements.txt...
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check internet connection and retry.
    pause
    exit /b 1
)

echo.
echo [VERIFY] Validating bundled Stage-1 YOLO and Stage-2 Condition models...
".venv\Scripts\python.exe" -c "import sys; sys.path.insert(0,'v3/scripts'); from engine_v3 import ParcelDetectorEngine; e=ParcelDetectorEngine(); a=e._ensure_condition_analyzer(); assert e.model_status['state']=='LOADED' and a.available, e.model_status; print('[OK] Models verified on device:', e.device)"
if errorlevel 1 (
    echo [ERROR] Model self-check failed. Verify that v2\models and v3\models files were extracted completely.
    pause
    exit /b 1
)

echo.
echo ================================================================
echo   Setup Complete! Double-click start_windows.bat to launch.
echo ================================================================
pause
exit /b 0
"""

START_WINDOWS_BAT = r"""@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment (.venv) not found.
    echo Please run setup_windows.bat first.
    pause
    exit /b 1
)

if not exist "v2\models\parcel_detector_experimental_best.pt" (
    echo [ERROR] Stage-1 model missing: v2\models\parcel_detector_experimental_best.pt
    echo Please extract the entire ZIP archive before running.
    pause
    exit /b 1
)

if not exist "v3\models\clip_vit_b32_condition.pt" (
    echo [ERROR] Stage-2 condition model missing: v3\models\clip_vit_b32_condition.pt
    echo Please extract the entire ZIP archive before running.
    pause
    exit /b 1
)

echo ================================================================
echo   Starting ParcelVision AI V3 Dashboard...
echo   Browser will open http://127.0.0.1:8790 automatically when ready.
echo   Press Ctrl+C in this window to stop the server.
echo ================================================================

".venv\Scripts\python.exe" v3\scripts\dashboard_server.py --host 127.0.0.1 --port 8790 --autostart camera:0 --open-browser
if errorlevel 1 (
    echo [ERROR] Dashboard server exited with an error.
    pause
    exit /b 1
)
pause
exit /b 0
"""

SETUP_MAC_CMD = """#!/bin/bash
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.11 || command -v python3)
if [ -z "$PY" ]; then
  echo "[ERROR] Python 3.10+ is required."
  exit 1
fi
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import sys; sys.path.insert(0,'v3/scripts'); from engine_v3 import ParcelDetectorEngine; e=ParcelDetectorEngine(); a=e._ensure_condition_analyzer(); assert e.model_status['state']=='LOADED' and a.available; print('READY on', e.device)"
echo "Setup complete! Run ./start_mac.command"
"""

START_MAC_CMD = """#!/bin/bash
cd "$(dirname "$0")"
if [ ! -x ".venv/bin/python" ]; then
  echo "Run ./setup_mac.command first."
  exit 1
fi
.venv/bin/python v3/scripts/dashboard_server.py --host 127.0.0.1 --port 8790 --autostart camera:0 --open-browser
"""

README_WINDOWS_MD = """# ParcelVision AI V3 — Windows 팀원 공유용 독립 실행 가이드

본 배포 패키지(`ParcelVision_v3_Windows.zip`)는 Mac 개발 환경에 의존하지 않고 **Windows 노트북(NVIDIA CUDA GPU 또는 CPU 자동 전환)**에서 바로 실행되도록 **1단계 택배 검출 가중치**와 **2단계 정상·불량 외관 판별 가중치**를 모두 오프라인 내장한 버전입니다.

---

## 1. 포함된 AI 모델 구성

1. **1단계 택배 위치 검출 모델**: `v2/models/parcel_detector_experimental_best.pt` (YOLO11n 50-Epoch 학습본)
2. **2단계 외관 정상·불량 판별 모델**: `v3/models/clip_vit_b32_condition.pt` (순수 PyTorch 오프라인 비전 인코더 + 5클래스·배경 임베딩 내장 — 런타임 추가 다운로드 불필요)
   - *주의*: 본 2단계 외관 판별기는 정식 불량 데이터셋 지도학습 전 단계의 **실험용 비전-언어 보조 판별기**이며, 확정된 일반화 정확도를 주장하지 않습니다. 로봇팔 자동 작동(`robot_ready`)은 안전을 위해 `false`로 고정되어 있습니다.

---

## 2. Windows 설치 및 실행 순서

1. **반드시 전체 압축 해제**: ZIP 파일 내부에서 바로 더블클릭하지 말고, 바탕화면이나 원하는 폴더에 **모두 압축 해제**하세요 (한글 폴더 경로 지원).
2. **최초 1회 설치 (`setup_windows.bat` 더블클릭)**:
   - Python 3.10 이상이 필요합니다 (미설치 시 https://www.python.org/downloads/ 에서 Python 3.11 설치 시 **`Add python.exe to PATH`** 체크).
   - 자동으로 `.venv` 가상환경을 만들고 NVIDIA GPU가 있으면 CUDA 버전을, 없으면 CPU 버전을 설치한 뒤 내장 모델 2종의 정상 로드 여부를 검증합니다.
3. **대시보드 실행 (`start_windows.bat` 더블클릭)**:
   - 서버가 준비되는 즉시 기본 브라우저(Edge/Chrome)에서 **`http://127.0.0.1:8790`** 이 자동으로 열립니다.

---

## 3. 색상 및 판별 표시 기준

- **정상 (`NORMAL`) — 초록색 박스**: `box_normal` (정상 상자), `bag_normal` (정상 비닐)
- **불량 의심 (`DEFECT`) — 빨간색 박스**: `box_dent` (상자 찌그러짐), `box_tear` (상자 찢어짐), `bag_tear` (비닐 찢어짐), `box_orientation` (운송장이 윗면에 없음)
- **검토 필요 / 빈 배경 (`REVIEW` / `NO_PARCEL_DETECTED`) — 노란색 표시**: 경계 구간이거나 운송장 위치가 가려졌거나 화면에 택배가 없는 경우 정상 판정을 보류합니다.
- **오류 (`ERROR`) — 주황/빨간색 경고**: 가중치 누락·손상·추론 실패 시 절대 정상(`NORMAL`)으로 처리하지 않고 `ERROR`를 표시합니다.
- 상단 드롭다운에서 언제든 **`🔒 보수 모드 (UNVERIFIED 고정)`** 로도 전환할 수 있습니다.

---

## 4. 카메라 연결 실패 시 해결 방법

- **권한 확인**: `Windows 설정 > 개인 정보 및 보안 > 카메라`에서 **카메라 액세스**와 **데스크톱 앱에서 카메라에 액세스하도록 허용**을 모두 켜세요.
- **타 앱 점유 해제**: Zoom, Teams, 기본 카메라 앱 등이 웹캠을 사용 중이면 닫은 뒤 대시보드에서 **`▶ 시작`** 버튼을 누르세요.
- **외장 USB 웹캠**: 내장 카메라 외 USB 웹캠을 사용할 경우 `DirectShow` 백엔드로 자동 연결됩니다.
"""


def build_zip() -> dict:
    stage1_pt = ROOT / "v2" / "models" / "parcel_detector_experimental_best.pt"
    stage2_pt = V3_DIR / "models" / "clip_vit_b32_condition.pt"
    if not stage1_pt.is_file() or not stage2_pt.is_file():
        raise FileNotFoundError(f"Missing required model weights: stage1={stage1_pt.is_file()}, stage2={stage2_pt.is_file()}")

    # 배치 파일이 100% 순수 ASCII인지 사전 검증 (Windows CP949 cmd.exe 안전성 보장)
    SETUP_WINDOWS_BAT.encode("ascii")
    START_WINDOWS_BAT.encode("ascii")

    stage_root = Path(tempfile.mkdtemp(prefix="pv_win_v3_stage_"))
    pkg_dir = stage_root / "ParcelVision_v3"
    try:
        (pkg_dir / "v2" / "models").mkdir(parents=True)
        (pkg_dir / "v3" / "models").mkdir(parents=True)
        (pkg_dir / "v3" / "scripts").mkdir(parents=True)

        shutil.copy2(stage1_pt, pkg_dir / "v2" / "models" / stage1_pt.name)
        shutil.copy2(stage2_pt, pkg_dir / "v3" / "models" / stage2_pt.name)
        v4_det_pt = ROOT / "v4" / "models" / "label_detector_best.pt"
        v4_cond_pt = ROOT / "v4" / "models" / "condition_classifier_best.pt"
        if v4_det_pt.is_file():
            (pkg_dir / "v4" / "models").mkdir(parents=True, exist_ok=True)
            shutil.copy2(v4_det_pt, pkg_dir / "v4" / "models" / v4_det_pt.name)
        if v4_cond_pt.is_file():
            (pkg_dir / "v4" / "models").mkdir(parents=True, exist_ok=True)
            shutil.copy2(v4_cond_pt, pkg_dir / "v4" / "models" / v4_cond_pt.name)
        (pkg_dir / "v3" / "config").mkdir(parents=True)
        shutil.copy2(V3_DIR / "config" / "judgment_policy.yaml", pkg_dir / "v3" / "config" / "judgment_policy.yaml")
        for sname in ("engine_v3.py", "condition_analyzer.py", "local_damage_analyzer.py",
                      "box_orientation.py", "supervised_v4.py", "tracker_v31.py", "dashboard_server.py"):
            shutil.copy2(V3_DIR / "scripts" / sname, pkg_dir / "v3" / "scripts" / sname)

        (pkg_dir / "requirements.txt").write_text(REQUIREMENTS_DIST, encoding="utf-8")
        (pkg_dir / "setup_windows.bat").write_bytes(SETUP_WINDOWS_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
        (pkg_dir / "start_windows.bat").write_bytes(START_WINDOWS_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
        (pkg_dir / "setup_mac.command").write_text(SETUP_MAC_CMD, encoding="utf-8")
        (pkg_dir / "start_mac.command").write_text(START_MAC_CMD, encoding="utf-8")
        os.chmod(pkg_dir / "setup_mac.command", 0o755)
        os.chmod(pkg_dir / "start_mac.command", 0o755)
        (pkg_dir / "README_WINDOWS.md").write_text(README_WINDOWS_MD, encoding="utf-8")

        DESKTOP_ZIP.parent.mkdir(parents=True, exist_ok=True)
        file_entries = []
        with zipfile.ZipFile(DESKTOP_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(pkg_dir.rglob("*")):
                if p.is_file():
                    arc = p.relative_to(stage_root).as_posix()
                    zf.write(p, arc)
                    file_entries.append({"path": arc, "size_bytes": p.stat().st_size})

        zip_mb = round(DESKTOP_ZIP.stat().st_size / (1024 * 1024), 2)
        info = {
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "zip_path": str(DESKTOP_ZIP),
            "zip_size_mb": zip_mb,
            "file_count": len(file_entries),
            "files": file_entries,
        }
        return info
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    res = build_zip()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
