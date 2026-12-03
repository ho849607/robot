"""ParcelVision 공통 설정 및 유틸리티.

- 모든 경로는 프로젝트 루트 기준이며, 환경변수 PARCELVISION_ROOT 로 루트를 바꿀 수 있다
  (코드 테스트용 임시 루트 등).
- 원본(raw_data)은 절대 수정하지 않는다. 모든 변환 결과는 processed/ 에 저장된다.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
from PIL import Image, ImageOps

try:  # HEIC 지원
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False

ROOT = Path(os.environ.get("PARCELVISION_ROOT", Path(__file__).resolve().parents[1])).resolve()
# Ultralytics 설정 파일을 프로젝트 내부에 보관 (다른 프로젝트에 영향 없음)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

RAW_DIR = ROOT / "raw_data"
PROCESSED_DIR = ROOT / "processed"
PROC_IMG_DIR = PROCESSED_DIR / "images"
MANIFEST_CSV = PROCESSED_DIR / "manifest.csv"
ANNOTATIONS_CSV = PROCESSED_DIR / "annotations.csv"
PII_MASKS_JSON = PROCESSED_DIR / "pii_masks.json"
DATASET_DIR = ROOT / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
REPORTS_DIR = ROOT / "reports"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
READINESS_JSON = REPORTS_DIR / "readiness.json"

CLASS_NAMES: List[str] = ["bag_normal", "bag_tear", "box_normal", "box_dent", "box_tear"]
CLASS_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(CLASS_NAMES)}
NORMAL_CLASSES = {"bag_normal", "box_normal"}
DEFECT_CLASSES = {"bag_tear", "box_dent", "box_tear"}
REVIEW_FOLDER = "review"  # 파손 여부가 불명확한 이미지를 넣는 폴더 (학습에 사용되지 않음)

IMAGE_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi"}

PROCESSED_MAX_SIDE = 1920  # 전처리 이미지 최대 변 길이 (원본은 그대로 보존)


def is_normal(name: str) -> bool:
    return name in NORMAL_CLASSES


def is_defect(name: str) -> bool:
    return name in DEFECT_CLASSES


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_image(path: Path) -> Image.Image:
    """HEIC/JPG/PNG 로드 + EXIF 회전 보정 + RGB 변환."""
    img = Image.open(path)
    img.load()
    img = ImageOps.exif_transpose(img)  # EXIF Orientation 보정
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def exif_datetime(path: Path) -> Optional[str]:
    """촬영 시각(DateTimeOriginal) 문자열 'YYYY:MM:DD HH:MM:SS' 또는 None."""
    try:
        img = Image.open(path)
        exif = img.getexif()
        dt = None
        try:
            sub = exif.get_ifd(0x8769)  # ExifIFD
            dt = sub.get(36867) or sub.get(36868)
        except Exception:
            pass
        dt = dt or exif.get(306)
        return str(dt) if dt else None
    except Exception:
        return None


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    import cv2

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[dict], fieldnames: Optional[Iterable[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def select_device() -> dict:
    """GPU 지원 여부에 따라 device / batch 자동 결정."""
    import torch

    if torch.cuda.is_available():
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        batch = 16 if mem_gb >= 8 else 8
        return {"device": 0, "batch": batch, "kind": "cuda",
                "name": torch.cuda.get_device_name(0), "mem_gb": round(mem_gb, 1)}
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return {"device": "mps", "batch": 8, "kind": "mps", "name": "Apple Silicon GPU (MPS)"}
    return {"device": "cpu", "batch": 4, "kind": "cpu", "name": "CPU"}


def yolo_line_to_xyxy(line: str, w: int, h: int):
    parts = line.split()
    cid = int(parts[0])
    cx, cy, bw, bh = map(float, parts[1:5])
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return cid, [x1, y1, x2, y2]


def xyxy_to_yolo(box, w: int, h: int):
    x1, y1, x2, y2 = box
    x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
