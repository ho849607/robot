"""One-click Windows launcher for the packaged box damage dashboard.

The virtual environment is shared across extracted package versions. A changed
requirements file triggers an update on the next launch.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import socket
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
MODEL = ROOT / "v4/models/package_damage_public_best.pt"
REFERENCE = ROOT / "v4/models/normal_reference.npz"
REFERENCE_CLIP = ROOT / "v3/models/clip_vit_b32_condition.pt"


def available_port() -> int:
    for port in range(8790, 8800):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("Ports 8790–8799 are in use. Close an old ParcelVision server and retry.")


def ensure_environment() -> Path:
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required. Install it from python.org.")
    local_appdata = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    venv_dir = local_appdata / "ParcelVision" / "venv"
    python = venv_dir / "Scripts/python.exe"
    marker = venv_dir / "parcelvision_requirements.sha256"
    if not python.is_file():
        print("First launch: creating a shared Python environment...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    digest = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if not marker.is_file() or marker.read_text(encoding="ascii").strip() != digest:
        print("Installing the model dependencies. This may take several minutes on the first launch...", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)], check=True)
        marker.write_text(digest, encoding="ascii")
    return python


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()
    if not all(path.is_file() for path in (MODEL, REFERENCE, REFERENCE_CLIP)):
        raise RuntimeError("A model or reference file is missing. Extract the full ZIP before launching.")
    python = ensure_environment()
    if args.setup_only:
        print("Setup complete. Run start_windows.bat.", flush=True)
        return 0
    port = available_port()
    url = f"http://127.0.0.1:{port}/"
    print(f"Opening the box damage dashboard: {url}", flush=True)
    if port != 8790:
        print("Port 8790 belongs to another server. Use the NEW browser tab shown above.", flush=True)
    env = os.environ.copy()
    env["PARCELVISION_PACKAGE_DAMAGE"] = str(MODEL)
    env["PARCELVISION_NORMAL_REFERENCE"] = str(REFERENCE)
    env["PARCELVISION_REFERENCE_CLIP"] = str(REFERENCE_CLIP)
    try:
        return subprocess.run([str(python), str(ROOT / "v3/scripts/dashboard_server.py"),
                               "--host", "127.0.0.1", "--port", str(port),
                               "--autostart", "none", "--open-browser"],
                              cwd=ROOT, env=env, check=False).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
