"""Build a local Windows preview ZIP with pinned public damage weights.

Includes the provided CLIP visual encoder and a compact reference bank, but no
source photos or review records.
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
    "v4/models/label_detector_best.pt", "v4/windows_launcher.py",
    "v3/models/clip_vit_b32_condition.pt", "v4/models/normal_reference.npz",
]

SETUP = r"""@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python v4\windows_launcher.py --setup-only
) else (
  py -3 v4\windows_launcher.py --setup-only
)
if errorlevel 1 echo Setup failed. Check the error above.
pause
"""

START = r"""@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python v4\windows_launcher.py
) else (
  py -3 v4\windows_launcher.py
)
if errorlevel 1 pause
"""

REQUIREMENTS = """torch>=2.2\ntorchvision>=0.17\nultralytics>=8.3,<8.4\nopencv-python>=4.8\nnumpy>=1.24,<3\nPillow>=10\nPyYAML>=6\n"""

README = """# ParcelVision V4 박스 파손 확인용 (Windows)

1. ZIP을 모두 풀고 `start_windows.bat`을 실행하세요. 최초 한 번만 필요한 패키지를 자동 설치합니다. Python 3.11+와 첫 실행 시 인터넷 연결이 필요합니다. `setup_windows.bat`은 미리 설치하고 싶을 때만 사용합니다.
2. 이후 새 버전에서도 `start_windows.bat`만 실행하면 같은 설치 환경을 재사용합니다. 기본 주소는 http://127.0.0.1:8790/ 이며 이전 서버가 8790을 사용 중이면 다음 빈 포트(보통 8791)에서 새 브라우저 탭이 열립니다. 반드시 **새로 열린 주소**에서 사진을 업로드하세요. 카메라는 대시보드에서 시작합니다. 화면 상단에 **박스 파손 판별 활성**이 표시되는지 확인하세요.
3. 정상 / 파손 / 재검토는 박스 외관 기준입니다. 운송장 위치와 상자 방향은 판정 기준이 아닙니다. 공개 모델의 `Normal` 점수가 80% 이상이면 정상입니다. 70~80%는 정상 참고 상자 21개와 별도 시각 모델이 모두 동의할 때만 정상으로 판정하며, 그 외에는 REVIEW입니다. 공개 모델이 `Damaged`로 판단한 경우에는 참고 상자가 판정을 뒤집지 않습니다.

`v4/models/label_detector_best.pt`와 `v3/models/clip_vit_b32_condition.pt`는 기존 사용자 가중치이며 SHA-256으로 확인했습니다. `v4/models/package_damage_public_best.pt`는 cvtechniques/PackageDamage 공개 연구 모델(MIT)입니다. 정상 참고 특징 벡터는 사용자 Drive의 정상 후보 상자 사진에서 만들었으며 원본 사진은 ZIP에 포함하지 않았습니다. 공개 데이터의 사진은 별도로 검토했지만 정상 참고 벡터에 넣지 않았습니다. 이 패키지는 **시험용 버전**이며 사용자 사진으로 모델 가중치를 재학습한 결과가 아닙니다. 생성 찌그러짐 사진과 기존 정상 사진으로 제한적으로 점검했으며, 실물 파손 박스의 독립 검증 전에는 로봇팔 작동에 쓰지 마세요.
"""


def build(out: Path):
    from download_public_damage_model import SHA256

    public = ROOT / "v4/models/package_damage_public_best.pt"
    if not public.is_file() or hashlib.sha256(public.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Pinned public weights missing or checksum mismatch")
    detector = ROOT / "v4/models/label_detector_best.pt"
    if not detector.is_file() or hashlib.sha256(detector.read_bytes()).hexdigest() != "5c666175a1ff3091cd262c88b3fd3868d5cc331d5832523f76e9b24bd29b9352":
        raise ValueError("Provided V4 detector weights missing or checksum mismatch")
    clip = ROOT / "v3/models/clip_vit_b32_condition.pt"
    if not clip.is_file() or hashlib.sha256(clip.read_bytes()).hexdigest() != "d7f46c5b06c36561f479926f3e117a8327a23bed6eaa726baa90aae69e140b1d":
        raise ValueError("Provided CLIP weights missing or checksum mismatch")
    reference = ROOT / "v4/models/normal_reference.npz"
    if not reference.is_file():
        raise ValueError("Private normal-reference bank missing; build it locally first")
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
