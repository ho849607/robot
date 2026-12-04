"""Build a local Windows preview ZIP with pinned public damage weights.

Does not include photos, review records, or the old CLIP model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "v3/scripts/dashboard_server.py", "v3/scripts/engine_v3.py",
    "v3/scripts/public_damage_v4.py", "v3/scripts/supervised_v4.py",
    "v3/scripts/condition_analyzer.py", "v3/scripts/local_damage_analyzer.py",
    "v3/scripts/box_orientation.py", "v3/scripts/tracker_v31.py",
    "v3/config/judgment_policy.yaml", "v4/models/package_damage_public_best.pt",
    "v4/models/label_detector_best.pt",
]

SETUP = r"""@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3.11 or later is required. Install it from python.org.
    pause
    exit /b 1
  )
  set "PY_CMD=python"
) else (
  set "PY_CMD=py -3"
)
if not exist ".venv\Scripts\python.exe" %PY_CMD% -m venv .venv
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed.
  pause
  exit /b 1
)
echo Setup complete. Run start_windows.bat.
pause
"""

START = r"""@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)
set "PV_PORT=8790"
".venv\Scripts\python.exe" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1',8790))==0)"
if errorlevel 1 (
  echo Port 8790 is occupied by an older server. Opening this version on port 8791.
  set "PV_PORT=8791"
)
".venv\Scripts\python.exe" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1',int(sys.argv[1])))==0)" %PV_PORT%
if errorlevel 1 (
  echo [ERROR] Port %PV_PORT% is also occupied. Close an existing ParcelVision server and retry.
  pause
  exit /b 1
)
set "PARCELVISION_PACKAGE_DAMAGE=%~dp0v4\models\package_damage_public_best.pt"
echo Starting the damage model dashboard at http://127.0.0.1:%PV_PORT%/
".venv\Scripts\python.exe" v3\scripts\dashboard_server.py --host 127.0.0.1 --port %PV_PORT% --autostart none --open-browser
if errorlevel 1 pause
"""

REQUIREMENTS = """torch>=2.2\ntorchvision>=0.17\nultralytics>=8.3,<8.4\nopencv-python>=4.8\nnumpy>=1.24,<3\nPillow>=10\nPyYAML>=6\n"""

README = """# ParcelVision V4 박스 파손 확인용 (Windows)

1. ZIP을 모두 풀고 `setup_windows.bat`을 한 번 실행합니다. Python 3.11+와 인터넷 연결이 필요합니다.
2. `start_windows.bat`을 실행하세요. 기본 주소는 http://127.0.0.1:8790/ 이며 이전 서버가 8790을 사용 중이면 새 창이 http://127.0.0.1:8791/ 로 열립니다. 반드시 **새로 열린 주소**에서 사진을 업로드하세요. 카메라는 대시보드에서 시작합니다. 화면 상단에 **박스 파손 판별 활성**이 표시되는지 확인하세요.
3. 정상 / 파손 / 재검토는 박스 외관 기준입니다. 운송장 위치와 상자 방향은 판정 기준이 아닙니다. 80% 미만 점수는 REVIEW입니다.

`v4/models/label_detector_best.pt`는 기존 사용자 가중치이며 SHA-256으로 확인했습니다. `v4/models/package_damage_public_best.pt`는 cvtechniques/PackageDamage 공개 연구 모델(MIT)입니다. 이 패키지는 공개 모델을 제공 사진에 적용한 **시험용 버전**이며, 사용자 사진으로 재학습한 결과가 아닙니다. 생성 찌그러짐 사진과 기존 정상 사진의 제한된 점검만 수행했습니다. 실물 파손 박스의 독립 검증 전에는 자동 분류나 로봇팔 작동에 쓰지 마세요. 개인 사진은 이 ZIP에 포함하지 않았습니다.
"""


def build(out: Path):
    from download_public_damage_model import SHA256

    public = ROOT / "v4/models/package_damage_public_best.pt"
    if not public.is_file() or hashlib.sha256(public.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Pinned public weights missing or checksum mismatch")
    detector = ROOT / "v4/models/label_detector_best.pt"
    if not detector.is_file() or hashlib.sha256(detector.read_bytes()).hexdigest() != "5c666175a1ff3091cd262c88b3fd3868d5cc331d5832523f76e9b24bd29b9352":
        raise ValueError("Provided V4 detector weights missing or checksum mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    prefix = "ParcelVision_v4_box_condition/"
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in FILES:
            archive.write(ROOT / name, prefix + name)
        for name, data in [("setup_windows.bat", SETUP), ("start_windows.bat", START),
                           ("requirements.txt", REQUIREMENTS), ("README_WINDOWS.md", README)]:
            archive.writestr(prefix + name, data.replace("\n", "\r\n") if name.endswith(".bat") else data)
        hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}
        archive.writestr(prefix + "BUILD_MANIFEST.json", json.dumps({"files": hashes, "public_model_sha256": SHA256,
                                                                       "condition_model_verified": False}, indent=2))
    print(out, out.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
