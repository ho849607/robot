"""시스템 환경 점검: OS, Python, CPU, GPU, 메모리, CUDA/MPS 지원 여부.

결과: reports/environment.json, reports/environment.md
"""
from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime

from common import REPORTS_DIR, write_json


def _sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main():
    info = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "os": f"{platform.system()} {platform.release()}",
        "os_detail": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
    }
    if platform.system() == "Darwin":
        info["macos_version"] = _sh("sw_vers -productVersion")
        info["cpu"] = _sh("sysctl -n machdep.cpu.brand_string")
        mem = _sh("sysctl -n hw.memsize")
        info["memory_gb"] = round(int(mem) / 1024**3, 1) if mem else None
        info["cpu_cores"] = _sh("sysctl -n hw.ncpu")
    else:
        info["cpu"] = platform.processor() or _sh("lscpu | grep 'Model name' | cut -d: -f2")
        try:
            import os
            info["memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
            info["cpu_cores"] = os.cpu_count()
        except Exception:
            pass

    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        from common import select_device

        info["selected_device"] = select_device()
    except ImportError:
        info["torch"] = None
    for mod in ["ultralytics", "cv2", "numpy", "PIL", "pillow_heif", "imagehash", "matplotlib"]:
        try:
            m = __import__(mod)
            info[f"ver_{mod}"] = getattr(m, "__version__", "ok")
        except Exception as e:
            info[f"ver_{mod}"] = f"MISSING ({e.__class__.__name__})"

    sel = info.get("selected_device", {})
    if sel.get("kind") == "cuda":
        rec = "로컬 CUDA GPU 학습 가능"
    elif sel.get("kind") == "mps":
        rec = ("CUDA 없음. Apple Silicon MPS 로 로컬 학습 가능(소규모 데이터셋에 적합). "
               "대규모 학습이나 MPS 오류 시 notebooks/ParcelVision_Training.ipynb 로 Colab GPU 사용 권장")
    else:
        rec = "GPU 없음. Google Colab GPU 사용 권장 (notebooks/ParcelVision_Training.ipynb)"
    info["recommendation"] = rec

    write_json(REPORTS_DIR / "environment.json", info)
    lines = ["# 환경 점검 보고서", ""] + [f"- **{k}**: {v}" for k, v in info.items()]
    (REPORTS_DIR / "environment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k, v in info.items():
        print(f"{k:22s}: {v}")


if __name__ == "__main__":
    main()
