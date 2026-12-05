"""ParcelVision AI V3 — 핵심 추론·실시간 스트림 제어·로봇 좌표 분리·141장 상자 검토 엔진.

원칙:
  1. 기존 50 Epoch 가중치(v2/models/parcel_detector_experimental_best.pt)를 재학습 없이 그대로 로드하고 SHA-256 무결성을 검증한다.
  2. raw_data/, v1 산출물, v2 산출물을 절대 수정·삭제하지 않으며 모든 V3 상태와 로그는 v3/ 하위에만 기록한다.
  3. 객체 인식 박스는 파란색 BGR(255,0,0), 미판정(UNVERIFIED) 상태는 노란색 BGR(0,255,255)으로 표시한다.
  4. 카메라 픽셀 좌표계(image_pixel)와 로봇 베이스 좌표계(robot_base_mm)를 명시적으로 분리하고 캘리브레이션 전 robot_ready=false 를 강제한다.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import platform
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

V3_DIR = Path(__file__).resolve().parents[1]
ROOT = V3_DIR.parent
V2_DIR = ROOT / "v2"

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

EXPECTED_BEST_SHA256 = "4971236351611cecee116c152fe6fb70a04f50bacf35d6c0385102d7c7df0a6c"
DEFAULT_WEIGHTS = V2_DIR / "models" / "parcel_detector_experimental_best.pt"
DEFAULT_V4_DETECTOR = ROOT / "v4" / "models" / "label_detector_best.pt"
DEFAULT_V4_CONDITION = ROOT / "v4" / "models" / "condition_classifier_best.pt"
CONDITION_VERIFIED_JSON = V2_DIR / "models" / "condition_model_verified.json"

STATE_DIR = V3_DIR / "state"
REPORTS_DIR = V3_DIR / "reports"
RUNS_DIR = V3_DIR / "runs"
DECISIONS_JSON = STATE_DIR / "box_review_decisions.json"
DECISIONS_CSV = STATE_DIR / "box_review_decisions.csv"
BOX_AI_CACHE_JSON = STATE_DIR / "box_ai_predictions.json"
UPLOADED_BOXES_DIR = STATE_DIR / "uploaded_boxes"

FIVE_CLASSES = ["bag_normal", "bag_tear", "box_normal", "box_dent", "box_tear"]
REVIEW_CLASSES = FIVE_CLASSES + ["box_orientation", "box_wet"]
NORMAL_CLASSES = {"bag_normal", "box_normal"}
DEFECT_CLASSES = {"bag_tear", "box_dent", "box_tear", "box_wet", "box_orientation"}

BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
GREEN = (0, 200, 0)
RED = (0, 0, 235)
ORANGE_ERR = (0, 140, 255)

def get_camera_permission_guide() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return (
            "Windows 설정 > 개인 정보 및 보안 > 카메라 에서 '카메라 액세스'와 "
            "'데스크톱 앱에서 카메라에 액세스하도록 허용'을 켜고, 다른 앱(Zoom/Teams/카메라 앱)이 웹캠을 점유 중인지 확인하세요."
        )
    if sys_name == "Darwin":
        return (
            "macOS 시스템 설정 > 개인정보 보호 및 보안 > 카메라 에서 현재 실행 중인 터미널/IDE "
            "(Terminal, iTerm2, Antigravity, Cursor 등)의 카메라 권한 스위치를 켜고 재시작하세요."
        )
    return "시스템 카메라 연결 상태 및 사용자 계정의 비디오 장치 권한(/dev/video*)을 확인하세요."


MACOS_CAMERA_GUIDE = get_camera_permission_guide()


def imread_safe(path: Path) -> np.ndarray | None:
    """Windows 한글 경로(바탕 화면 등)에서도 안전하게 동작하는 유니코드 호환 이미지 로더."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_safe(path: Path, img: np.ndarray, quality: int = 92) -> bool:
    """Windows 한글 경로에서도 안전하게 동작하는 유니코드 호환 이미지 저장기."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_device(requested: str | None = None) -> str:
    """Windows에서는 MPS를 절대 참조하지 않고 CUDA 지원 시 '0'(GPU), 미지원 시 'cpu'로 자동 전환."""
    if requested and requested.lower() != "auto":
        if platform.system() == "Windows" and requested.lower() == "mps":
            requested = None  # Windows에서 실수로 mps가 전달되어도 안전하게 무시하고 자동 감지
        else:
            return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if platform.system() == "Darwin" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def is_condition_model_verified() -> bool:
    try:
        return bool(json.loads(CONDITION_VERIFIED_JSON.read_text(encoding="utf-8")).get("verified") is True)
    except Exception:
        return False


def box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection_area(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


class ParcelDetectorEngine:
    """기존 V3 가중치 보존 및 V4 지도학습 가중치(label_detector_best.pt / condition_classifier_best.pt) 자동/선택 연동 엔진."""

    supervised = None

    def __init__(self, weights: Path = DEFAULT_WEIGHTS, device: str | None = None):
        self.weights = weights
        self.device = select_device(device)
        self._infer_lock = threading.Lock()
        self.model = None
        self.condition_analyzer = None
        self.supervised = None
        self.model_status: dict[str, Any] = {
            "state": "UNLOADED",
            "weights_path": str(weights),
            "weights_name": weights.name,
            "device": self.device,
            "sha256": None,
            "sha256_matches_v2_baseline": False,
            "condition_model_verified": False,
            "stage2_clip_ready": False,
            "error": None,
        }
        public_damage = os.environ.get("PARCELVISION_PACKAGE_DAMAGE")
        if public_damage:
            from public_damage_v4 import PublicDamageInspector
            checkpoint = Path(public_damage).expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Public package damage checkpoint missing: {checkpoint}")
            reference_path = os.environ.get("PARCELVISION_NORMAL_REFERENCE")
            clip_weights = os.environ.get("PARCELVISION_REFERENCE_CLIP")
            self.supervised = PublicDamageInspector(checkpoint, self.device,
                                                    reference_path=reference_path,
                                                    clip_weights=clip_weights)
            self.model = self.supervised.detector
            sha = sha256_file(checkpoint)
            self.model_status.update(
                state="LOADED", weights_path=str(checkpoint), weights_name=checkpoint.name,
                sha256=sha, classes={0: "box"}, inspection_mode="V4_PUBLIC_DAMAGE",
                inspection_scope="box_condition_only", condition_weights_path=str(checkpoint),
                condition_weights_sha256=sha, supervised_condition_ready=True,
                stage2_clip_ready=None, condition_model_verified=False,
                normal_reference_ready=self.supervised.reference_bank is not None,
                v3_legacy_weights_preserved=DEFAULT_WEIGHTS.is_file(),
                error=None,
            )
            return
        env_det = os.environ.get("PARCELVISION_V4_DETECTOR")
        if env_det and env_det.strip().lower() in ("0", "none", "false", "legacy"):
            det_v4 = None
        elif env_det:
            det_v4 = env_det
        elif weights == DEFAULT_WEIGHTS and DEFAULT_V4_DETECTOR.is_file():
            det_v4 = str(DEFAULT_V4_DETECTOR)
        else:
            det_v4 = None

        if det_v4:
            from supervised_v4 import SupervisedInspector
            env_cond = os.environ.get("PARCELVISION_V4_CONDITION")
            if env_cond and env_cond.strip().lower() in ("0", "none", "false"):
                cond_v4 = None
            elif env_cond:
                cond_v4 = env_cond
            elif DEFAULT_V4_CONDITION.is_file():
                cond_v4 = str(DEFAULT_V4_CONDITION)
            else:
                cond_v4 = None
            aux_analyzer = self._ensure_condition_analyzer()
            self.supervised = SupervisedInspector(det_v4, cond_v4, self.device, experimental_analyzer=aux_analyzer, appearance_only=True)
            self.model = self.supervised.detector
            self.model_status.update(
                state="LOADED",
                weights_path=str(det_v4),
                weights_name=Path(det_v4).name,
                sha256=sha256_file(Path(det_v4)),
                v3_legacy_weights_preserved=DEFAULT_WEIGHTS.is_file(),
                v3_legacy_sha256_matches=(sha256_file(DEFAULT_WEIGHTS) == EXPECTED_BEST_SHA256) if DEFAULT_WEIGHTS.is_file() else False,
                classes={0: 'box'},
                inspection_mode="V4_SUPERVISED",
                inspection_scope="box_condition_only",
                condition_weights_path=str(cond_v4) if cond_v4 else None,
                condition_weights_sha256=sha256_file(Path(cond_v4)) if (cond_v4 and Path(cond_v4).is_file()) else None,
                stage2_clip_ready=bool(aux_analyzer and aux_analyzer.available),
                supervised_condition_ready=bool(self.supervised.body is not None),
                error=None,
            )
        else:
            self._load()

    def _ensure_condition_analyzer(self):
        if self.condition_analyzer is None:
            from condition_analyzer import ParcelConditionAnalyzer
            # PyTorch 디바이스 문자열 변환 ('0' -> 'cuda:0')
            cond_dev = f"cuda:{self.device}" if str(self.device).isdigit() else str(self.device)
            self.condition_analyzer = ParcelConditionAnalyzer(device=cond_dev)
            self.model_status["stage2_clip_ready"] = self.condition_analyzer.available
            self.model_status["stage2_weights_path"] = str(self.condition_analyzer.weights_path)
            if self.condition_analyzer.error:
                self.model_status["stage2_clip_error"] = self.condition_analyzer.error
        return self.condition_analyzer

    def _load(self) -> None:
        if not self.weights.is_file():
            self.model_status.update(state="ERROR", error=f"WEIGHTS_NOT_FOUND: {self.weights}")
            return
        try:
            digest = sha256_file(self.weights)
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights))
            # 1회 더미 워밍업으로 초기 지연 제거 ((1,3,640,640) 단일 고정 형상으로 MPS 그래프 재컴파일 원천 방지)
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            with self._infer_lock:
                self.model.predict(dummy, imgsz=640, device=self.device, verbose=False)
            self.model_status.update(
                state="LOADED",
                sha256=digest,
                sha256_matches_v2_baseline=(digest == EXPECTED_BEST_SHA256),
                classes=self.model.names,
                condition_model_verified=is_condition_model_verified(),
                multiscale_wide_tiling=True,
                error=None,
            )
        except Exception as e:
            self.model_status.update(state="ERROR", error=f"WEIGHTS_LOAD_FAILED: {e.__class__.__name__}: {e}")

    @staticmethod
    def _merge_boxes_nms(cands: list[tuple[list[float], str, float, bool, bool]], iou_thr: float = 0.45,
                         contain_thr: float = 0.70) -> list[tuple[list[float], str, float]]:
        """타일 경계에 걸친 동일 광폭 객체는 외접 박스로 병합(Seam-Union)하고, 중복 박스는 IoU+IoMin NMS로 제거."""
        # 1) 인접 타일 절단선(seam)에서 수직 범위가 일치하고 수평으로 겹치는 동일 객체 조각 병합
        merged_seam = list(cands)
        changed = True
        while changed:
            changed = False
            for i in range(len(merged_seam)):
                bi, ni, si, l_seam_i, r_seam_i = merged_seam[i]
                for j in range(i + 1, len(merged_seam)):
                    bj, nj, sj, l_seam_j, r_seam_j = merged_seam[j]
                    if ni != nj:
                        continue
                    # 수직 중첩 비율 계산
                    vy = max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
                    min_h = max(1.0, min(bi[3] - bi[1], bj[3] - bj[1]))
                    vx = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0]))
                    min_w = max(1.0, min(bi[2] - bi[0], bj[2] - bj[0]))
                    seam_pair = (r_seam_i and l_seam_j) or (r_seam_j and l_seam_i)
                    if seam_pair and (vy / min_h >= 0.72) and (vx / min_w >= 0.15):
                        ub = [min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])]
                        merged_seam[i] = (ub, ni, max(si, sj), l_seam_i and l_seam_j, r_seam_i and r_seam_j)
                        merged_seam.pop(j)
                        changed = True
                        break
                if changed:
                    break

        # 2) 신뢰도·면적 기준 정렬 후 IoU + 포함도(IoMin) 억제
        ordered = sorted(merged_seam, key=lambda x: x[2] * (box_area(x[0]) ** 0.08), reverse=True)
        kept: list[tuple[list[float], str, float]] = []
        for b, name, score, _, _ in ordered:
            suppress = False
            ab = max(1.0, box_area(b))
            for kb, _, _ in kept:
                inter = intersection_area(b, kb)
                if inter <= 0:
                    continue
                ak = max(1.0, box_area(kb))
                iou = inter / (ab + ak - inter)
                iomin = inter / min(ab, ak)
                if iou >= iou_thr or iomin >= contain_thr:
                    suppress = True
                    break
            if not suppress:
                kept.append((b, name, score))
        return kept

    def infer_frame(self, frame: np.ndarray, conf: float = 0.25, imgsz: int = 640,
                    wide_tiling: bool = True, condition_mode: str = "unverified_only", fast_live: bool = False, retry_center: bool = False) -> tuple[list[dict], float]:
        if getattr(self, "supervised", None) is not None:
            return self.supervised.inspect(frame, conf=conf, condition_mode=condition_mode)
        if self.model is None:
            raise RuntimeError(self.model_status.get("error") or "MODEL_NOT_LOADED")
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        # 초광각 다중 배치(w/h >= 1.95)에서는 중첩 정사각 슬라이딩 타일(2~3장) + Seam-Union NMS로 3개 이상 동시 인식,
        # 일반 16:9(1920x1080) 이하에서는 정사각 패딩 단일 패스로 고속(10~15 FPS) 1~2개 동시 인식을 수행한다.
        if wide_tiling and w >= int(h * 1.95):
            win = h
            n_tiles = 2 if w <= int(h * 2.15) else 3
            xs = sorted(set(int(round(i * (w - win) / max(1, n_tiles - 1))) for i in range(n_tiles)))
            batch_imgs = [cv2.resize(frame[:, x:x + win], (imgsz, imgsz), interpolation=cv2.INTER_AREA) for x in xs]

            with self._infer_lock:
                res_list = [
                    self.model.predict(im, conf=conf, imgsz=imgsz, device=self.device, verbose=False)[0]
                    for im in batch_imgs
                ]

            cands: list[tuple[list[float], str, float, bool, bool]] = []
            scale_tile = win / float(imgsz)
            for x_off, res in zip(xs, res_list):
                for b in res.boxes:
                    x1, y1, x2, y2 = (float(v) * scale_tile for v in b.xyxy[0])
                    l_seam = (x_off > 0 and x1 <= win * 0.025)
                    r_seam = (x_off + win < w and x2 >= win * 0.975)
                    cands.append(([x1 + x_off, y1, x2 + x_off, y2], str(res.names[int(b.cls)]), float(b.conf), l_seam, r_seam))

            merged = self._merge_boxes_nms(cands)
        else:
            with self._infer_lock:
                res = self.model.predict(frame, conf=conf, imgsz=imgsz, device=self.device, verbose=False)[0]
            merged = [
                ([max(0.0, float(b.xyxy[0][0])), max(0.0, float(b.xyxy[0][1])),
                  min(float(w), float(b.xyxy[0][2])), min(float(h), float(b.xyxy[0][3]))],
                 str(res.names[int(b.cls)]), float(b.conf))
                for b in res.boxes
            ]

        # Retry a central crop only on demand after empty full-frame detection.
        if fast_live and retry_center and not merged and min(h, w) >= 320:
            side = int(min(h, w) * 0.70)
            ox, oy = (w - side) // 2, (h - side) // 2
            crop = cv2.resize(frame[oy:oy + side, ox:ox + side], (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            with self._infer_lock:
                res = self.model.predict(crop, conf=conf, imgsz=imgsz, device=self.device, verbose=False)[0]
            scale = side / float(imgsz)
            for b in res.boxes:
                x1, y1, x2, y2 = (float(v) * scale for v in b.xyxy[0])
                merged.append(([max(float(ox), ox + x1), max(float(oy), oy + y1),
                                min(float(ox + side), ox + x2), min(float(oy + side), oy + y2)],
                               str(res.names[int(b.cls)]), float(b.conf)))

        verified = is_condition_model_verified()
        analyzer = self._ensure_condition_analyzer() if condition_mode == "ai_clip" else None

        # 화면 좌->우, 상->하 순으로 안정적인 object_id 부여
        raw_boxes = []
        for (x1, y1, x2, y2), name, score in merged:
            cx = round((x1 + x2) / 2.0, 1)
            cy = round((y1 + y2) / 2.0, 1)
            raw_boxes.append((cx, cy, x1, y1, x2, y2, name, score))
        raw_boxes.sort(key=lambda item: (round(item[0] / 80.0), item[1]))

        objects = []
        for idx, (cx, cy, x1, y1, x2, y2, name, score) in enumerate(raw_boxes):
            if x2 <= x1 or y2 <= y1:
                continue
            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            if analyzer is not None:
                cond, out_cls = "UNVERIFIED", "parcel"
            elif verified and name in NORMAL_CLASSES:
                cond, out_cls = "NORMAL", name
            elif verified and name in DEFECT_CLASSES:
                cond, out_cls = "DEFECT", name
            else:
                cond, out_cls = "UNVERIFIED", name

            objects.append({
                "object_id": idx,
                "class": out_cls,
                "detector_class": name,
                "confidence": round(score, 4),
                "bbox": bbox,
                "center_x": cx,
                "center_y": cy,
                "coordinate_system": "image_pixel",
                "camera_coordinates": {
                    "coordinate_system": "image_pixel",
                    "origin": "top_left",
                    "units": "px",
                    "bbox_xyxy": bbox,
                    "center_x": cx,
                    "center_y": cy,
                    "width_px": round(x2 - x1, 1),
                    "height_px": round(y2 - y1, 1),
                },
                "robot_coordinates": {
                    "coordinate_system": "robot_base_mm",
                    "units": "mm",
                    "calibrated": False,
                    "x_mm": None,
                    "y_mm": None,
                    "z_mm": None,
                },
                "condition": cond,
                "robot_ready": False,
            })
        if analyzer is not None and objects:
            from local_damage_analyzer import evaluate_parcels_three_stage
            objects = evaluate_parcels_three_stage(frame, objects, analyzer, fast_live=fast_live)
            if fast_live:
                for obj in objects:
                    # Low detector confidence may find a small object, but is not sufficient for a normal verdict.
                    if obj["confidence"] < 0.25 and obj["condition"] == "NORMAL":
                        obj["condition"] = "REVIEW"
                        obj.setdefault("decision_reasons", []).append("Low detector confidence: normal verdict held")
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return objects, infer_ms

    def analyze_photo_bytes(self, raw_bytes: bytes, filename: str = "upload.jpg", conf: float = 0.22) -> dict[str, Any]:
        """업로드된 사진 바이트(JPG/PNG/HEIC)에 대해 1단계 박스 검출(+폴백) 및 2단계 정상·불량 외관 판별 수행."""
        import base64
        import io
        from PIL import Image, ImageOps

        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:
            pass

        if self.model is None:
            return {
                "filename": filename,
                "photo_status": "ERROR",
                "error": self.model_status.get("error") or "STAGE1_MODEL_NOT_LOADED",
                "parcel_count": 0,
                "robot_ready": False,
                "objects": [],
            }

        try:
            pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        except Exception as e:
            return {
                "filename": filename,
                "photo_status": "ERROR",
                "error": f"IMAGE_DECODE_ERROR: {e}",
                "parcel_count": 0,
                "robot_ready": False,
                "objects": [],
            }

        if max(pil_im.size) > 1600:
            sc = 1600.0 / max(pil_im.size)
            pil_im = pil_im.resize((int(round(pil_im.size[0] * sc)), int(round(pil_im.size[1] * sc))), Image.LANCZOS)
        bgr = cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        t0 = time.perf_counter()
        is_v4 = getattr(self, "supervised", None) is not None
        analyzer = self._ensure_condition_analyzer() if not is_v4 else None
        objects, _ = self.infer_frame(bgr, conf=conf, wide_tiling=True, condition_mode="v4_hybrid" if is_v4 else "ai_clip")
        used_fallback = False
        presence_prob = 1.0 if objects else (analyzer.check_parcel_presence(bgr) if analyzer is not None else 0.0)

        # 1단계 YOLO 박스가 없을 때:
        #   - 2단계 모델 로드 실패 상태면 ERROR 반환 (절대 정상 처리 안 함)
        #   - 실제 근접 택배가 존재하는 경우(presence_prob >= 0.72)에만 전경 폴백 박스 생성
        #   - 택배가 없는 빈 배경(presence_prob < 0.72)이면 억지 박스를 만들지 않고 NO_PARCEL_DETECTED(REVIEW) 반환
        if not objects and analyzer is not None:
            if not analyzer.available:
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                vis_err = self.render_frame(bgr, [], 0.0, total_ms, f"ERROR:{filename}", stream_state="ERROR")
                ok, buf = cv2.imencode(".jpg", vis_err, [cv2.IMWRITE_JPEG_QUALITY, 90])
                return {
                    "filename": filename,
                    "photo_status": "ERROR",
                    "error": analyzer.error or "STAGE2_CONDITION_MODEL_UNAVAILABLE",
                    "width": w,
                    "height": h,
                    "inference_ms": total_ms,
                    "parcel_count": 0,
                    "robot_ready": False,
                    "objects": [],
                    "annotated_jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii") if ok else "",
                }
            if presence_prob >= 0.72:
                from condition_analyzer import fallback_foreground_bbox
                from local_damage_analyzer import evaluate_parcels_three_stage
                fb_box = fallback_foreground_bbox(bgr)
                cx = round((fb_box[0] + fb_box[2]) / 2.0, 1)
                cy = round((fb_box[1] + fb_box[3]) / 2.0, 1)
                used_fallback = True
                fallback_obj = {
                    "object_id": 0,
                    "class": "parcel",
                    "detector_class": "parcel_closeup_fallback",
                    "confidence": round(presence_prob, 4),
                    "bbox": fb_box,
                    "center_x": cx,
                    "center_y": cy,
                    "coordinate_system": "image_pixel",
                    "camera_coordinates": {
                        "coordinate_system": "image_pixel",
                        "origin": "top_left",
                        "units": "px",
                        "bbox_xyxy": fb_box,
                        "center_x": cx,
                        "center_y": cy,
                        "width_px": round(fb_box[2] - fb_box[0], 1),
                        "height_px": round(fb_box[3] - fb_box[1], 1),
                    },
                    "robot_coordinates": {
                        "coordinate_system": "robot_base_mm",
                        "units": "mm",
                        "calibrated": False,
                        "x_mm": None,
                        "y_mm": None,
                        "z_mm": None,
                    },
                    "condition": "UNVERIFIED",
                    "robot_ready": False,
                }
                objects = evaluate_parcels_three_stage(bgr, [fallback_obj], analyzer, is_fallback_bbox=True)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not objects:
            photo_status = "NO_PARCEL_DETECTED"
        elif any(o["condition"] == "ERROR" for o in objects):
            photo_status = "ERROR"
        elif any(o["condition"] == "DEFECT" for o in objects):
            photo_status = "DEFECT"
        elif all(o["condition"] == "NORMAL" for o in objects):
            photo_status = "NORMAL"
        else:
            photo_status = "REVIEW"

        vis = self.render_frame(bgr, objects, 1000.0 / max(total_ms, 1.0), total_ms, f"photo:{filename}", stream_state=photo_status)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        return {
            "filename": filename,
            "photo_status": photo_status,
            "parcel_presence_prob": round(presence_prob, 4),
            "width": w,
            "height": h,
            "inference_ms": total_ms,
            "used_foreground_fallback": used_fallback,
            "parcel_count": len(objects),
            "robot_ready": False,
            "objects": objects,
            "annotated_jpeg_b64": b64,
        }

    @staticmethod
    def render_frame(frame: np.ndarray, objects: list[dict], fps: float, infer_ms: float,
                     source_label: str, stream_state: str = "RUNNING") -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        s = max(0.52, min(w, h) / 960.0)
        lw = max(2, int(round(3 * s)))
        font = cv2.FONT_HERSHEY_SIMPLEX

        bar_h = int(44 * s) + 12
        cv2.rectangle(vis, (0, 0), (w, bar_h), (24, 24, 28), -1)
        cond_summary = sorted({o.get("condition", "UNVERIFIED") for o in objects})
        cond_label = ",".join(cond_summary) if cond_summary else "NONE"
        hud = (
            f"[{stream_state}] {source_label} | Parcels: {len(objects)} | "
            f"FPS: {fps:.1f} | Infer: {infer_ms:.1f}ms | Status: {cond_label}"
        )
        cv2.putText(vis, hud, (12, int(bar_h * 0.68)), font, 0.58 * s, YELLOW, 2, cv2.LINE_AA)

        for o in objects:
            x1, y1, x2, y2 = (int(round(v)) for v in o["bbox"])
            cx, cy = int(round(o["center_x"])), int(round(o["center_y"]))
            b_col = {"NORMAL": GREEN, "DEFECT": RED, "REVIEW": YELLOW, "ERROR": ORANGE_ERR}.get(o["condition"], BLUE)
            s_col = {"NORMAL": GREEN, "DEFECT": RED, "REVIEW": YELLOW, "ERROR": ORANGE_ERR}.get(o["condition"], YELLOW)

            cv2.rectangle(vis, (x1, y1), (x2, y2), b_col, lw)
            for reg in o.get("analyzed_regions") or []:
                if reg.get("status") not in ("NORMAL_REGION", "UNCERTAIN"):
                    continue
                ax, ay, bx, by = (int(round(v)) for v in reg["bbox"])
                cv2.rectangle(vis, (ax, ay), (bx, by), GREEN if reg["status"] == "NORMAL_REGION" else YELLOW, 1)
            for reg in o.get("damage_regions") or []:
                ax, ay, bx, by = (int(round(v)) for v in reg["bbox"])
                cv2.rectangle(vis, (ax, ay), (bx, by), RED, lw)
                cv2.putText(vis, str(reg.get("label", "SUSPECTED DAMAGE")), (max(0, ax), max(12, ay - 4)), font, 0.42 * s, RED, 1, cv2.LINE_AA)
            for reg in o.get("label_regions") or []:
                ax, ay, bx, by = map(lambda v:int(round(v)),reg["bbox"])
                color = GREEN if reg["label"] == "label_top" else RED
                cv2.rectangle(vis,(ax,ay),(bx,by),color,lw)
                cv2.putText(vis,reg["label"],(ax,max(12,ay-4)),font,.5*s,color,2,cv2.LINE_AA)
            arm = max(12, int(16 * s))
            cv2.line(vis, (cx - arm, cy), (cx + arm, cy), b_col, lw)
            cv2.line(vis, (cx, cy - arm), (cx, cy + arm), b_col, lw)
            cv2.circle(vis, (cx, cy), max(4, lw + 1), YELLOW, -1)

            c_prob_txt = f" (N:{o['normal_prob']*100:.0f}%/D:{o['defect_prob']*100:.0f}%)" if o.get("normal_prob") is not None and o.get("defect_prob") is not None else ""
            t1 = f"#{o['object_id']} {o.get('condition_class', o['class'])} Conf:{o['confidence']:.2f} Center:({cx},{cy})px"
            t2 = f"STATUS: {o['condition']}{c_prob_txt} | robot_ready: false"
            if o.get("appearance_advisory"):
                t2 = f"STATUS: {o['condition']} | ESTIMATE: {o.get('appearance_class', '-')} / {o.get('appearance_condition', '-')}"
            (w1, h1), _ = cv2.getTextSize(t1, font, 0.56 * s, 2)
            (w2, h2), _ = cv2.getTextSize(t2, font, 0.52 * s, 2)
            ty = y1 - 10 if y1 - (h1 + h2 + 28) > bar_h + 6 else max(bar_h + h1 + 10, y1 + h1 + 12)
            tx = max(4, min(x1, w - max(w1, w2) - 14))

            t1_fg = (0, 0, 0) if o["condition"] == "REVIEW" else (255, 255, 255)
            t2_fg = (255, 255, 255) if o["condition"] in ("NORMAL", "DEFECT") else (0, 0, 0)
            cv2.rectangle(vis, (tx, ty - h1 - 8), (tx + w1 + 10, ty + 6), b_col, -1)
            cv2.putText(vis, t1, (tx + 5, ty), font, 0.56 * s, t1_fg, 2, cv2.LINE_AA)
            ty2 = ty + h2 + 16
            cv2.rectangle(vis, (tx, ty2 - h2 - 8), (tx + w2 + 10, ty2 + 6), s_col, -1)
            cv2.putText(vis, t2, (tx + 5, ty2), font, 0.52 * s, t2_fg, 2, cv2.LINE_AA)

        return vis


def make_placeholder_jpeg(title: str, subtitle: str, is_error: bool = False) -> bytes:
    canvas = np.full((540, 960, 3), (26, 30, 38), dtype=np.uint8)
    accent = (0, 90, 255) if is_error else YELLOW
    cv2.rectangle(canvas, (24, 24), (936, 516), accent, 2)
    cv2.putText(canvas, title, (56, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, accent, 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle[:85], (56, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 225, 235), 1, cv2.LINE_AA)
    if len(subtitle) > 85:
        cv2.putText(canvas, subtitle[85:170], (56, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 225, 235), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else b""


class RealtimeStreamController:
    """웹 대시보드용 시작(start) / 일시정지(pause) / 종료(stop) 지원 스트림 컨트롤러."""

    def __init__(self, engine: ParcelDetectorEngine):
        self.engine = engine
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._analysis_gate = threading.Lock()
        self._control_lock = threading.Lock()
        self._capture_epoch = 0
        self.analysis_jpeg = make_placeholder_jpeg("WAITING FOR ANALYSIS", "No completed inspection yet.")
        self.analysis_state = "IDLE"
        self.analysis_sequence = 0
        self._live_review = []
        self._live_review_revision = 0
        self._live_review_signatures = {}
        self._live_review_pending = {}
        self.analysis_capture_time = None
        self._analysis_signature = None
        self._analysis_regions = []
        self.state = "STOPPED"  # STOPPED | RUNNING | PAUSED | ERROR
        self.source_spec = "camera:0"
        self.conf = 0.25 if getattr(engine, "supervised", None) is not None else 0.15
        self.mirror_camera = True
        self.condition_mode = "v4_hybrid" if getattr(engine, "supervised", None) is not None else "ai_clip"
        self.loop_video = True
        self.camera_status: dict[str, Any] = {
            "state": "IDLE",
            "source": "camera:0",
            "width": None,
            "height": None,
            "error": None,
            "permission_guide": MACOS_CAMERA_GUIDE,
        }
        self.metrics: dict[str, Any] = {
            "fps": 0.0,
            "inference_ms": 0.0,
            "parcel_count": 0,
            "max_confidence": 0.0,
            "mean_confidence": 0.0,
            "frames_processed": 0,
        }
        self.latest_objects: list[dict] = []
        self.latest_jpeg: bytes = make_placeholder_jpeg(
            "ParcelVision V3 Stream Ready",
            "Click [Start] to begin live camera or video object detection."
        )
        self.updated_at: str = datetime.now().isoformat(timespec="milliseconds")

    def _open_capture(self, spec: str):
        if spec.startswith("camera:"):
            idx = int(spec.split(":", 1)[1])
            sys_name = platform.system()
            if sys_name == "Darwin":
                backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
            elif sys_name == "Windows":
                # Windows에서는 DirectShow(CAP_DSHOW)를 우선 시도하고 실패 시 기본(MSMF) 백엔드로 폴백
                backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
            else:
                backends = [cv2.CAP_ANY]

            cap = None
            for be in backends:
                cand = cv2.VideoCapture(idx, be) if be != cv2.CAP_ANY else cv2.VideoCapture(idx)
                if cand.isOpened():
                    cap = cand
                    break
                cand.release()

            if cap is None or not cap.isOpened():
                raise RuntimeError(f"CAMERA_NOT_AVAILABLE (index={idx}): 카메라 연결 또는 OS 카메라 권한을 확인하세요.")
                        # Backends may ignore this hint; continuous reading below also drops queued frames.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(25):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, frame, False
                time.sleep(0.04)
            cap.release()
            raise RuntimeError(f"CAMERA_FRAME_READ_FAILED (index={idx}): 프레임 수신 실패(권한 미승인 또는 타 앱 점유).")
        else:
            vpath = Path(spec.split(":", 1)[1]) if spec.startswith("video:") else Path(spec)
            if not vpath.is_absolute():
                vpath = (ROOT / vpath).resolve()
            if not vpath.is_file():
                raise RuntimeError(f"VIDEO_NOT_FOUND: {vpath}")
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                raise RuntimeError(f"VIDEO_OPEN_FAILED: {vpath}")
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                raise RuntimeError(f"VIDEO_EMPTY: {vpath}")
            return cap, frame, True

    def _clear_analysis_locked(self, state: str) -> None:
        self._capture_epoch += 1
        self.latest_objects = []
        self.analysis_state = state
        self.analysis_capture_time = None
        self._analysis_signature = None
        self._analysis_regions = []
        self._live_review_signatures.clear()
        self._live_review_pending.clear()
        self.analysis_sequence += 1
        self.analysis_jpeg = make_placeholder_jpeg(state, "No current inspection result.")
        self.metrics.update(inference_ms=0.0, analysis_fps=0.0, parcel_count=0, displaying_analyzed_frame=False,
                            max_confidence=0.0, mean_confidence=0.0, analysis_error=None)

    def start(self, source_spec: str | None = None, conf: float | None = None,
              condition_mode: str | None = None, mirror_camera: bool | None = None) -> dict:
        # Serialize start/stop; never reuse the stop event of a previous capture.
        with self._control_lock:
            self._stop_capture()
            if self._thread and self._thread.is_alive():
                return self.get_payload()
            if source_spec:
                self.source_spec = source_spec
            if conf is not None:
                self.conf = max(0.05, min(0.95, float(conf)))
            if mirror_camera is not None:
                self.mirror_camera = bool(mirror_camera)
            if condition_mode in ("v4_hybrid", "ai_clip", "unverified_only"):
                self.condition_mode = condition_mode
            event = threading.Event()
            self._stop_evt = event
            with self._lock:
                self.state = "STARTING"
                self.camera_status.update(state="CONNECTING", source=self.source_spec, error=None)
                self.metrics["frames_processed"] = 0
                self.metrics["preview_frames"] = 0
                self._clear_analysis_locked("ANALYZING")
            self._thread = threading.Thread(target=self._loop, args=(event,), daemon=True)
            self._thread.start()
        # Return immediately; the browser polls for the first preview.
        return self.get_payload()

    def pause(self) -> dict:
        with self._control_lock, self._lock:
            if self.state == "RUNNING":
                self.state = "PAUSED"
                self.camera_status["state"] = "PAUSED"
                self._clear_analysis_locked("PAUSED")
                self.metrics["fps"] = 0.0
                self.updated_at = datetime.now().isoformat(timespec="milliseconds")
        return self.get_payload()

    def _stop_capture(self) -> None:
        self._stop_evt.set()
        th = self._thread
        if th and th.is_alive():
            th.join(timeout=2.0)
        alive = bool(th and th.is_alive())
        if not alive:
            self._thread = None
        with self._lock:
            self.state = "ERROR" if alive else "STOPPED"
            self.camera_status.update(state=self.state, error="CAMERA_STOP_TIMEOUT" if alive else None)
            self.metrics["fps"] = 0.0
            self._clear_analysis_locked(self.state)
            self.latest_jpeg = make_placeholder_jpeg(self.state, "Camera capture stopped.", is_error=alive)
            self.updated_at = datetime.now().isoformat(timespec="milliseconds")

    def stop(self) -> dict:
        with self._control_lock:
            self._stop_capture()
        return self.get_payload()

    @staticmethod
    def _preview_jpeg(frame: np.ndarray) -> bytes:
        if frame.shape[1] > 1280:
            sc = 1280.0 / frame.shape[1]
            frame = cv2.resize(frame, (1280, int(round(frame.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
        return buf.tobytes() if ok else b""

    @staticmethod
    def _mirror_for_display(frame, objects):
        """Mirror only display geometry; original pixel/robot contract is unchanged."""
        w = frame.shape[1]
        def flip_box(b):
            return [w - b[2], b[1], w - b[0], b[3]]
        display = []
        for obj in objects:
            out = dict(obj)
            out["bbox"] = flip_box(obj["bbox"])
            out["center_x"] = w - obj["center_x"]
            for key in ("damage_regions", "analyzed_regions", "uncertain_regions", "label_regions"):
                out[key] = [{**reg, "bbox": flip_box(reg["bbox"])} for reg in obj.get(key) or []]
            display.append(out)
        return cv2.flip(frame, 1), display

    def _collect_live_review(self, frame, objects):
        """Snapshot only detected parcels; keep the exact verdict, not a new inference."""
        records = []
        h, w = frame.shape[:2]
        for obj in objects:
            if obj.get("condition") not in ("NORMAL", "DEFECT", "REVIEW", "ERROR"):
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in obj["bbox"])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            sig = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
            records.append((obj, sig, crop, (x1, y1)))
        return records

    def _publish_live_review_locked(self, records):
        """Bounded session history; no writes of webcam images to disk."""
        present_ids = set()
        for obj, sig, crop, (x1, y1) in records:
            oid = obj.get("object_id", 0)
            present_ids.add(oid)
            identity = (obj.get("condition"), obj.get("condition_class"), tuple(obj.get("defect_reasons") or []))
            old = self._live_review_signatures.get(oid)
            now = time.monotonic()
            pending = self._live_review_pending.get(oid)
            # Two consecutive consistent detections before creating an inspection entry.
            if not pending or pending[0] != identity or float(cv2.absdiff(sig, pending[1]).mean()) >= 12.0:
                self._live_review_pending[oid] = (identity, sig, 1)
                continue
            self._live_review_pending[oid] = (identity, sig, pending[2] + 1)
            if old and (now - old[2] < 1.2 or (old[0] == identity and float(cv2.absdiff(sig, old[1]).mean()) < 16.0)):
                continue
            # Crop to parcel and draw only on the exact inspected pixels.
            for reg in obj.get("analyzed_regions") or []:
                if reg.get("status") not in ("NORMAL_REGION", "UNCERTAIN"):
                    continue
                a, b, c, d = (int(round(v)) for v in reg["bbox"])
                cv2.rectangle(crop, (a-x1, b-y1), (c-x1, d-y1), GREEN if reg["status"] == "NORMAL_REGION" else YELLOW, 1)
            for reg in obj.get("damage_regions") or []:
                a, b, c, d = (int(round(v)) for v in reg["bbox"])
                cv2.rectangle(crop, (a-x1, b-y1), (c-x1, d-y1), RED, 3)
            for reg in obj.get("label_regions") or []:
                a, b, c, d = (int(round(v)) for v in reg["bbox"])
                lcol = GREEN if reg.get("label") == "label_top" else RED
                cv2.rectangle(crop, (max(0, a-x1), max(0, b-y1)), (min(crop.shape[1], c-x1), min(crop.shape[0], d-y1)), lcol, 3)
                cv2.putText(crop, str(reg.get("label", "label")), (max(2, a-x1), max(16, b-y1-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, lcol, 2, cv2.LINE_AA)
            jpg = self._preview_jpeg(crop)
            if not jpg:
                continue
            self._live_review_revision += 1
            self._live_review.insert(0, {
                "id": self._live_review_revision,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": self.source_spec,
                "condition": obj["condition"],
                "condition_class": obj.get("condition_class", obj.get("class", "parcel")),
                "detector_confidence": obj.get("confidence"),
                "inspection_scope": obj.get("inspection_scope"),
                "normal_prob": obj.get("normal_prob"),
                "defect_prob": obj.get("defect_prob"),

                "appearance_condition": obj.get("appearance_condition"),
                "appearance_class": obj.get("appearance_class"),
                "appearance_source": obj.get("appearance_source"),
                "appearance_final_condition": obj.get("appearance_final_condition"),
                "appearance_advisory": obj.get("appearance_advisory", False),
                "decision_reasons": obj.get("decision_reasons", []),
                "defect_reasons": obj.get("defect_reasons", []),
                "image_b64": base64.b64encode(jpg).decode("ascii"),
                "condition_verified": bool(obj.get("condition_verified", False)),
            })
            del self._live_review[12:]
            self._live_review_signatures[oid] = (identity, sig, now)
        for state in (self._live_review_signatures, self._live_review_pending):
            for oid in list(state):
                if oid not in present_ids:
                    del state[oid]

    def clear_live_review(self):
        with self._lock:
            self._live_review.clear()
            self._live_review_signatures.clear()
            self._live_review_pending.clear()
            self._live_review_revision += 1

    def get_live_review(self, after=-1):
        with self._lock:
            revision = self._live_review_revision
            return {"revision": revision, "records": list(self._live_review) if after != revision else None}

    @staticmethod
    def _scene_signature(frame):
        # Comparison is only for display, never classification.
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _scene_matches(current, previous, regions):
        if previous is None or current.shape != previous.shape:
            return False
        delta = cv2.absdiff(current, previous)
        if not regions and (float(delta.mean()) > 4.0 or float(np.mean(delta > 18)) > 0.035):
            return False
        for x1, y1, x2, y2 in regions:
            d = delta[y1:y2, x1:x2]
            if d.size and (float(d.mean()) > 4.0 or float(np.mean(d > 18)) > 0.035):
                return False
        return True

    def _loop(self, event: threading.Event) -> None:
        spec = self.source_spec
        cap = None
        wake = threading.Event()
        # Single overwrite slot: no FIFO/backlog of old frames.
        slot: dict[str, Any] = {}
        worker = None
        try:
            cap, first_frame, is_video_file = self._open_capture(spec)
            if event.is_set():
                return
            h0, w0 = first_frame.shape[:2]
            src_fps = cap.get(cv2.CAP_PROP_FPS) if is_video_file else 0.0
            period = 1.0 / min(max(src_fps, 8.0), 25.0) if is_video_file else 1.0 / 20.0
            with self._lock:
                if event.is_set():
                    return
                self.state = "RUNNING"
                self.camera_status.update(state="CONNECTED", source=spec, width=w0, height=h0, error=None)

            mirrored = spec.startswith("camera:") and self.mirror_camera

            def analyze_latest():
                last_seq = -1
                last_done = None
                last_retry = 0.0
                last_empty = True
                while not event.is_set():
                    if not wake.wait(0.1):
                        continue
                    # Old session inference must finish before a new session starts inference.
                    if not self._analysis_gate.acquire(timeout=0.1):
                        continue
                    try:
                        with self._lock:
                            if event.is_set() or self.state != "RUNNING":
                                wake.clear()
                                continue
                            sample = dict(slot)
                            wake.clear()
                        if not sample or sample["seq"] == last_seq:
                            continue
                        last_seq = sample["seq"]
                        frame = sample["frame"]
                        err = None
                        try:
                            retry = last_empty and time.monotonic() - last_retry >= 0.40
                            if retry:
                                last_retry = time.monotonic()
                            objects, infer_ms = self.engine.infer_frame(
                                frame, conf=sample["conf"], condition_mode=sample["mode"], fast_live=True, retry_center=retry)
                            last_empty = not objects
                            display_frame, display_objects = self._mirror_for_display(frame, objects) if mirrored else (frame, objects)
                            vis = self.engine.render_frame(display_frame, display_objects, 0.0, infer_ms,
                                                           "ANALYZED FRAME", stream_state="RESULT")
                            jpg = self._preview_jpeg(vis)
                            if not jpg:
                                raise RuntimeError("ANALYSIS_JPEG_FAILED")
                        except Exception as exc:
                            objects, infer_ms = [], 0.0
                            err = f"{type(exc).__name__}: {exc}"
                            jpg = make_placeholder_jpeg("ANALYSIS ERROR", err, is_error=True)
                        records = []
                        if not err:
                            try:
                                records = self._collect_live_review(frame, objects)
                            except Exception:
                                records = []
                        now = time.perf_counter()
                        rate = 1.0 / max(now - last_done, 0.001) if last_done else 0.0
                        last_done = now
                        with self._lock:
                            if (event.is_set() or self.state != "RUNNING"
                                    or sample["epoch"] != self._capture_epoch):
                                continue
                            self.latest_objects = objects
                            self.analysis_jpeg = jpg
                            self.analysis_capture_time = sample["captured"]
                            self._analysis_signature = self._scene_signature(frame) if not err else None
                            fh, fw = frame.shape[:2]
                            self._analysis_regions = [
                                (max(0, int(o["bbox"][0] * 160 / fw)), max(0, int(o["bbox"][1] * 90 / fh)),
                                 min(160, int(np.ceil(o["bbox"][2] * 160 / fw))), min(90, int(np.ceil(o["bbox"][3] * 90 / fh))))
                                for o in objects if "bbox" in o
                            ]
                            self.analysis_sequence += 1
                            try:
                                self._publish_live_review_locked(records)
                            except Exception as log_error:
                                self.metrics["live_review_error"] = type(log_error).__name__
                            self.analysis_state = "ERROR" if err or any(o.get("condition") == "ERROR" for o in objects) else "RESULT"
                            confs = [o["confidence"] for o in objects]
                            self.metrics.update(inference_ms=round(infer_ms, 2),
                                analysis_fps=round(rate, 2), parcel_count=len(objects),
                                max_confidence=round(max(confs), 4) if confs else 0.0,
                                mean_confidence=round(float(np.mean(confs)), 4) if confs else 0.0,
                                frames_processed=self.metrics["frames_processed"] + 1,
                                analysis_error=err)
                            self.updated_at = datetime.now().isoformat(timespec="milliseconds")
                    finally:
                        self._analysis_gate.release()

            worker = threading.Thread(target=analyze_latest, daemon=True)
            worker.start()
            frame = first_frame
            seq = 0
            last_preview = None
            last_publish = None
            fps_ema = 0.0
            while not event.is_set():
                tick = time.perf_counter()
                if seq:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_video_file and self.loop_video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                        if not ok or frame is None:
                            if is_video_file:
                                break
                            raise RuntimeError("CAMERA_FRAME_READ_FAILED")
                seq += 1
                with self._lock:
                    running = self.state == "RUNNING" and not event.is_set()
                    epoch = self._capture_epoch
                    if running:
                        slot.update(frame=frame, seq=seq, captured=tick, epoch=epoch,
                                    conf=self.conf, mode=self.condition_mode)
                        wake.set()
                if running and (last_publish is None or tick - last_publish >= period * 0.9):
                    signature = self._scene_signature(frame)
                    with self._lock:
                        analyzed = self.analysis_jpeg
                        previous = self._analysis_signature
                        regions = list(self._analysis_regions)
                        age = tick - self.analysis_capture_time if self.analysis_capture_time is not None else float("inf")
                        result_ok = self.analysis_state == "RESULT"
                        has_objects = bool(self.latest_objects)
                        analysis_error = self.analysis_state == "ERROR"
                    # Show the exact inspected image. Changes in scene return to live pending video.
                    matched = result_ok and has_objects and 0 <= age <= 2.0 and self._scene_matches(signature, previous, regions)
                    if matched:
                        jpg = analyzed
                    else:
                        preview = cv2.flip(frame, 1) if mirrored else frame.copy()
                        msg = "ANALYSIS ERROR" if analysis_error else ("NO PARCEL DETECTED" if result_ok and not has_objects and age <= 2.0 else "LIVE - ANALYZING")
                        cv2.putText(preview, msg, (12, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, YELLOW, 2, cv2.LINE_AA)
                        jpg = self._preview_jpeg(preview)
                    now = time.perf_counter()
                    if last_preview is not None:
                        instant = 1.0 / max(now - last_preview, 0.001)
                        fps_ema = instant if not fps_ema else 0.75 * fps_ema + 0.25 * instant
                    last_preview = now
                    last_publish = tick
                    with self._lock:
                        if not event.is_set() and self.state == "RUNNING" and epoch == self._capture_epoch:
                            if jpg:
                                self.latest_jpeg = jpg
                            self.metrics["displaying_analyzed_frame"] = bool(matched)
                            self.metrics["fps"] = round(fps_ema, 2)
                            self.metrics["preview_frames"] = self.metrics.get("preview_frames", 0) + 1
                # Live camera is continuously drained; only preview encoding is throttled.
                if is_video_file:
                    event.wait(max(0.0, period - (time.perf_counter() - tick)))
                elif not running:
                    event.wait(0.01)
        except Exception as exc:
            if not event.is_set():
                with self._lock:
                    self.state = "ERROR"
                    self.camera_status.update(state="CAMERA_ERROR", source=spec, error=str(exc))
                    self._clear_analysis_locked("ERROR")
                    self.latest_jpeg = make_placeholder_jpeg("CAMERA ERROR", str(exc), is_error=True)
                    self.metrics["fps"] = 0.0
        finally:
            if not event.is_set():
                with self._lock:
                    if self.state == "RUNNING":
                        self.state = "STOPPED"
                        self.camera_status.update(state="STOPPED")
                        self._clear_analysis_locked("STOPPED")
                        self.metrics["fps"] = 0.0
            event.set()
            wake.set()
            if cap is not None:
                cap.release()
            # In-flight inference may finish later, but cannot publish after event.set().

    def get_payload(self) -> dict[str, Any]:
        with self._lock:
            w = self.camera_status.get("width")
            h = self.camera_status.get("height")
            return {
                "schema_version": "parcelvision_v3_robot_contract",
                "timestamp": self.updated_at,
                "stream_state": self.state,
                "source": self.source_spec,
                "conf_threshold": self.conf,
                "condition_mode": self.condition_mode,
                "model_status": self.engine.model_status,
                "camera_status": dict(self.camera_status),
                "metrics": dict(self.metrics),
                "analysis_state": self.analysis_state,
                "analysis_sequence": self.analysis_sequence,
                "analysis_age_ms": round((time.perf_counter() - self.analysis_capture_time) * 1000.0) if self.analysis_capture_time is not None else None,
                "objects_are_last_analyzed_frame": True,
                "display_mirrored": self.source_spec.startswith("camera:") and self.mirror_camera,
                "coordinate_systems": {
                    "camera_frame": {
                        "coordinate_system": "image_pixel",
                        "origin": "top_left",
                        "units": "px",
                        "width": w,
                        "height": h,
                    },
                    "robot_frame": {
                        "coordinate_system": "robot_base_mm",
                        "units": "mm",
                        "calibrated": False,
                        "extrinsic_homography": None,
                        "note": "카메라 캘리브레이션 완료 전 픽셀 좌표를 로봇 구동 명령으로 직접 변환하지 마십시오.",
                    },
                },
                "condition_policy": "UNVERIFIED_ONLY (정상·불량 모델 미학습 — 파란색 객체 박스 / 노란색 미판정 고정)",
                "robot_ready": False,
                "robot_actuator_enabled": False,
                "objects": list(self.latest_objects),
            }


class BoxReviewStore:
    """신규 골판지 상자 141장 및 추가 업로드 상자에 대한 AI 정상·불량 판별 + 사람 확정 저장소."""

    def __init__(self, engine: ParcelDetectorEngine | None = None):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        UPLOADED_BOXES_DIR.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self._lock = threading.Lock()
        self.items: list[dict[str, Any]] = []
        self._by_uid: dict[str, dict[str, Any]] = {}
        self._review_infer_lock = threading.Lock()
        self.policy_version = ("v4-box-condition-only-v1-"+str(engine.model_status.get("sha256"))+"-"+str(engine.model_status.get("condition_weights_sha256"))) if engine is not None and getattr(engine,"supervised",None) is not None else "orientation-v2"
        self.ai_cache: dict[str, dict[str, Any]] = {}
        if BOX_AI_CACHE_JSON.is_file():
            try:
                self.ai_cache = json.loads(BOX_AI_CACHE_JSON.read_text(encoding="utf-8"))
                # Old cache has no pose result and must never yield NORMAL.
                self.ai_cache = {uid: result for uid, result in self.ai_cache.items()
                                 if result.get("policy_version") == self.policy_version}
            except Exception:
                self.ai_cache = {}
        self._load()

    def _save_ai_cache(self) -> None:
        BOX_AI_CACHE_JSON.write_text(json.dumps(self.ai_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def _apply_ai_fields(self, item: dict[str, Any]) -> None:
        uid = item["uid"]
        ai = self.ai_cache.get(uid)
        if ai:
            item["ai_condition"] = ai.get("condition", "REVIEW")
            item["ai_class"] = ai.get("predicted_class", item["suggested_candidate"])
            item["ai_normal_prob"] = ai.get("normal_prob", 0.0)
            item["ai_defect_prob"] = ai.get("defect_prob", 0.0)
            item["ai_class_probs"] = ai.get("class_probs", {})
            item["ai_orientation"] = ai.get("orientation", "unknown")
            for key in ("inspection_scope", "appearance_condition", "appearance_class", "appearance_source", "appearance_final_condition", "appearance_advisory", "condition_verified", "defect_reasons", "damage_regions", "analyzed_regions", "decision_reasons"):
                item[key] = ai.get(key)
            item["suggested_candidate"] = item["ai_class"]
            if (ai.get("inspection_scope") == "box_condition_only" or getattr(self.engine, "supervised", None) is not None) and item["ai_condition"] != "ERROR":
                item["candidate_reason"] = " / ".join(ai.get("decision_reasons") or ["외관 검토 필요"])
            elif item["ai_condition"] == "ERROR":
                item["candidate_reason"] = "AI 분석 오류: " + str(ai.get("condition_error") or "모델 또는 이미지 확인 필요")
            elif item["ai_condition"] == "DEFECT":
                item["candidate_reason"] = (
                    "상자 운송장 위치 불량(옆면 운송장 또는 윗면 운송장 미확인) — 직접 확인 후 확정하세요."
                    if item["ai_class"] == "box_orientation" else
                    f"AI 외관 분석 결과 불량 의심({item['ai_class']}, 불량확률 {item['ai_defect_prob']*100:.1f}%) — "
                    "모서리 눌림/찢어짐 부위를 확인 후 확정하세요."
                )
            elif item["ai_condition"] == "NORMAL":
                item["candidate_reason"] = (
                    f"AI 외관 분석 결과 정상 우세({item['ai_class']}, 정상확률 {item['ai_normal_prob']*100:.1f}%) — "
                    "육안 확인 후 확정하세요."
                )
            else:
                item["candidate_reason"] = (
                    f"AI 외관 분석 경계 구간(정상 {item['ai_normal_prob']*100:.1f}% / 불량 {item['ai_defect_prob']*100:.1f}%) — "
                    "세심한 육안 확인 필요"
                )
        else:
            item["ai_condition"] = "UNANALYZED"
            item["ai_class"] = item["suggested_candidate"]
            item["ai_normal_prob"] = None
            item["ai_defect_prob"] = None
            item["ai_class_probs"] = {}

    def _load(self) -> None:
        manifest_p = V2_DIR / "reports" / "manifest.csv"
        masks_p = V2_DIR / "reports" / "pii_masks_reviewed.json"
        saved = {}
        if DECISIONS_JSON.is_file():
            saved = json.loads(DECISIONS_JSON.read_text(encoding="utf-8")).get("decisions", {})

        self.items = []
        self._by_uid = {}

        if manifest_p.is_file():
            manifest_rows = list(csv.DictReader(manifest_p.open(encoding="utf-8-sig")))
            pii_masks = json.loads(masks_p.read_text(encoding="utf-8")) if masks_p.is_file() else {}
            for r in manifest_rows:
                if r["source"] != "new":
                    continue
                uid = r["uid"]
                bbox = json.loads(r["bbox_xyxy"])
                b_area = max(1.0, box_area(bbox))
                m_entry = pii_masks.get(uid, {})
                m_rects = m_entry.get("rects", []) if isinstance(m_entry, dict) else m_entry
                inter_sum = sum(intersection_area(bbox, mr) for mr in m_rects if isinstance(mr, list) and len(mr) == 4)
                mask_ratio = round(min(1.0, inter_sum / b_area), 3)

                if r["eligibility"] == "EXPERIMENTAL_ONLY" and r["quality_status"] == "PASS_HEURISTIC" and mask_ratio < 0.20:
                    suggested = "box_normal"
                    cand_tier = "HIGH_VISIBILITY_CANDIDATE"
                    cand_reason = f"상자 외관 {(1.0 - mask_ratio) * 100:.0f}% 노출·선명도 양호"
                elif r["eligibility"] == "EXPERIMENTAL_ONLY" and r["quality_status"] == "PASS_HEURISTIC" and mask_ratio < 0.50:
                    suggested = "box_normal"
                    cand_tier = "PARTIAL_MASK_CANDIDATE"
                    cand_reason = f"운송장 마스킹 {mask_ratio * 100:.0f}% 포함"
                else:
                    suggested = "REVIEW"
                    cand_tier = "HEAVY_MASK_OR_HOLD"
                    cand_reason = f"마스킹 비중({mask_ratio * 100:.0f}%) 또는 보류"

                dec = saved.get(uid, {})
                confirmed_cls = dec.get("confirmed_class")
                status = "HUMAN_CONFIRMED" if confirmed_cls in REVIEW_CLASSES else "REVIEW"

                item = {
                    "uid": uid,
                    "original_name": r["name"],
                    "parcel_id": r["parcel_id"],
                    "split": r["split"],
                    "eligibility": r["eligibility"],
                    "hold_reasons": r["hold_reasons"],
                    "blur_score": float(r["blur"]),
                    "bbox_xyxy": bbox,
                    "mask_overlap_ratio": mask_ratio,
                    "suggested_candidate": suggested,
                    "candidate_tier": cand_tier,
                    "candidate_reason": cand_reason,
                    "review_status": status,
                    "confirmed_class": confirmed_cls if confirmed_cls in REVIEW_CLASSES else None,
                    "reviewer": dec.get("reviewer", ""),
                    "notes": dec.get("notes", ""),
                    "updated_at": dec.get("updated_at"),
                    "custom_upload": False,
                }
                self._apply_ai_fields(item)
                self.items.append(item)
                self._by_uid[uid] = item

        # 팀원 노트북 등에서 직접 추가 업로드한 상자 사진들도 로드
        up_meta_p = UPLOADED_BOXES_DIR / "index.json"
        if up_meta_p.is_file():
            for up in json.loads(up_meta_p.read_text(encoding="utf-8")):
                uid = up["uid"]
                dec = saved.get(uid, {})
                confirmed_cls = dec.get("confirmed_class")
                item = {
                    **up,
                    "review_status": "HUMAN_CONFIRMED" if confirmed_cls in REVIEW_CLASSES else "REVIEW",
                    "confirmed_class": confirmed_cls if confirmed_cls in REVIEW_CLASSES else None,
                    "reviewer": dec.get("reviewer", ""),
                    "notes": dec.get("notes", ""),
                    "updated_at": dec.get("updated_at"),
                    "custom_upload": True,
                }
                self._apply_ai_fields(item)
                self.items.append(item)
                self._by_uid[uid] = item

        self._persist()

    def analyze_review_item(self, uid: str, force: bool = False) -> dict[str, Any]:
        """Inspect a selected dataset photo, preserve human decisions, save AI result only."""
        with self._review_infer_lock:
            with self._lock:
                if uid not in self._by_uid:
                    raise KeyError("Unknown review item")
                it = self._by_uid[uid]
                if not force and it.get("ai_condition") not in ("UNANALYZED", "ERROR"):
                    return dict(it)
                meta = dict(it)
            try:
                if self.engine is None:
                    raise RuntimeError("Engine not attached")
                analyzer = self.engine._ensure_condition_analyzer() if self.engine.supervised is None else None
                if analyzer is not None and not analyzer.available:
                    raise RuntimeError(analyzer.error or "MODEL_UNAVAILABLE")
                if meta.get("custom_upload"):
                    img_p = UPLOADED_BOXES_DIR / f"{uid}.jpg"
                else:
                    conv_p = V2_DIR / "converted" / f"{uid}.jpg"
                    img_p = conv_p if conv_p.is_file() else (V2_DIR / "masked" / f"{uid}.jpg")
                bgr = imread_safe(img_p)
                if bgr is None:
                    raise RuntimeError("IMAGE_READ_ERROR")
                if getattr(self.engine, "supervised", None) is not None:
                    found, _ = self.engine.supervised.inspect(bgr, condition_mode="v4_hybrid")
                    matches=[o for o in found if intersection_area(o["bbox"],meta["bbox_xyxy"])/max(1,box_area(o["bbox"])+box_area(meta["bbox_xyxy"])-intersection_area(o["bbox"],meta["bbox_xyxy"]))>=.5]
                    c_res=matches[0] if len(matches)==1 else {"condition":"REVIEW","condition_class":"REVIEW","inspection_scope":"box_condition_only","decision_reasons":["일치하는 상자 검출 실패"],"normal_prob":None,"defect_prob":None}
                else:
                    from local_damage_analyzer import evaluate_parcels_three_stage
                    c_res = evaluate_parcels_three_stage(bgr, [{"bbox": meta["bbox_xyxy"], "class": "parcel"}], analyzer)[0]
            except Exception as exc:
                c_res = {"condition": "ERROR", "condition_class": "REVIEW",
                         "condition_error": f"{type(exc).__name__}: {exc}"}
            with self._lock:
                self.ai_cache[uid] = {
                    "condition": c_res["condition"],
                    "predicted_class": c_res.get("condition_class", "REVIEW"),
                    "normal_prob": c_res.get("normal_prob"),
                    "defect_prob": c_res.get("defect_prob"),
                    "class_probs": c_res.get("class_probs", {}),
                    "orientation": c_res.get("orientation", "unknown"),
                    **{k: c_res[k] for k in ("inspection_scope", "appearance_condition", "appearance_class", "appearance_source", "appearance_final_condition", "appearance_advisory", "condition_verified", "defect_reasons", "damage_regions", "analyzed_regions", "decision_reasons", "condition_error") if k in c_res},
                    "policy_version": self.policy_version,
                    "inferred_at": datetime.now().isoformat(timespec="seconds"),
                    "device": str(self.engine.device) if self.engine is not None else "unknown",
                }
                self._apply_ai_fields(it)
                self._save_ai_cache()
                self._persist()
                return dict(it)

    def run_ai_judgment_all(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            targets = [it["uid"] for it in self.items if force or it.get("ai_condition") in ("UNANALYZED", "ERROR")]
        for uid in targets:
            self.analyze_review_item(uid, force=force)
        return self.summary()

    def add_uploaded_box_photo(self, raw_bytes: bytes, filename: str) -> dict[str, Any]:
        """상자 대시보드에 새 택배 사진을 추가하고 즉시 AI 정상·불량 판별까지 완료."""
        if self.engine is None:
            raise RuntimeError("Engine not attached")
        res = self.engine.analyze_photo_bytes(raw_bytes, filename=filename)
        if res.get("photo_status") == "ERROR":
            raise RuntimeError(res.get("error") or "PHOTO_ANALYSIS_ERROR")

        import io
        from PIL import Image, ImageOps
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:
            pass

        pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        if max(pil_im.size) > 1600:
            sc = 1600.0 / max(pil_im.size)
            pil_im = pil_im.resize((int(round(pil_im.size[0] * sc)), int(round(pil_im.size[1] * sc))), Image.LANCZOS)
        bgr = cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur_val = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)

        if res["objects"]:
            obj = res["objects"][0]
            cond = obj["condition"]
            pcls = obj.get("condition_class", obj["class"])
            bbox = obj["bbox"]
            n_prob = obj.get("normal_prob", 0.0)
            d_prob = obj.get("defect_prob", 0.0)
            c_probs = obj.get("class_probs", {})
        else:
            # 택배가 없는 배경 이미지인 경우 절대 정상으로 처리하지 않고 REVIEW(NO_PARCEL)로 등록
            cond = "REVIEW"
            pcls = "REVIEW"
            bbox = [round(w * 0.05, 1), round(h * 0.05, 1), round(w * 0.95, 1), round(h * 0.95, 1)]
            n_prob, d_prob, c_probs = None, None, {}

        with self._lock:
            idx_num = sum(1 for x in self.items if x.get("custom_upload")) + 1
            uid = f"upload_{idx_num:03d}"
            while uid in self._by_uid:
                idx_num += 1
                uid = f"upload_{idx_num:03d}"
            imwrite_safe(UPLOADED_BOXES_DIR / f"{uid}.jpg", bgr, quality=92)

            self.ai_cache[uid] = {
                "condition": cond,
                "predicted_class": pcls,
                "normal_prob": n_prob,
                "defect_prob": d_prob,
                "class_probs": c_probs,
                "orientation": obj.get("orientation", "unknown") if res["objects"] else "unknown",
                **({k: obj[k] for k in ("inspection_scope", "appearance_condition", "appearance_class", "appearance_source", "appearance_final_condition", "appearance_advisory", "condition_verified", "defect_reasons", "damage_regions", "analyzed_regions", "decision_reasons") if k in obj} if res["objects"] else {}),
                "policy_version": self.policy_version,
                "inferred_at": datetime.now().isoformat(timespec="seconds"),
                "device": str(self.engine.device),
            }
            self._save_ai_cache()

            base_meta = {
                "uid": uid,
                "original_name": filename,
                "parcel_id": "uploaded_batch",
                "split": "unassigned",
                "eligibility": "UPLOADED",
                "hold_reasons": "NO_PARCEL_DETECTED" if not res["objects"] else "",
                "blur_score": blur_val,
                "bbox_xyxy": bbox,
                "mask_overlap_ratio": 0.0,
                "suggested_candidate": pcls,
                "candidate_tier": "AI_ANALYZED_UPLOAD",
                "candidate_reason": "택배 미검출(빈 배경/비택배) — 검토 필요" if not res["objects"] else "",
            }
            up_meta_p = UPLOADED_BOXES_DIR / "index.json"
            existing = json.loads(up_meta_p.read_text(encoding="utf-8")) if up_meta_p.is_file() else []
            existing.append(base_meta)
            up_meta_p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

            item = {
                **base_meta,
                "review_status": "REVIEW",
                "confirmed_class": None,
                "reviewer": "",
                "notes": "",
                "updated_at": None,
                "custom_upload": True,
            }
            self._apply_ai_fields(item)
            self.items.insert(0, item)
            self._by_uid[uid] = item
            self._persist()
            return dict(item)

    def _persist(self) -> None:
        decisions = {
            it["uid"]: {
                "confirmed_class": it["confirmed_class"],
                "review_status": it["review_status"],
                "reviewer": it["reviewer"],
                "notes": it["notes"],
                "updated_at": it["updated_at"],
            }
            for it in self.items
            if it["confirmed_class"] or it["notes"] or it["updated_at"]
        }
        DECISIONS_JSON.write_text(
            json.dumps({"updated_at": datetime.now().isoformat(timespec="seconds"), "decisions": decisions},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        cols = [
            "uid", "original_name", "parcel_id", "split", "suggested_candidate", "candidate_tier",
            "mask_overlap_ratio", "review_status", "confirmed_class", "reviewer", "notes", "updated_at",
        ]
        with DECISIONS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(self.items)

    def update_decision(self, uid: str, selected_class: str | None, reviewer: str = "human", notes: str = "") -> dict:
        with self._lock:
            if uid not in self._by_uid:
                raise KeyError(f"Unknown uid: {uid}")
            it = self._by_uid[uid]
            if selected_class in (None, "", "REVIEW"):
                it["confirmed_class"] = None
                it["review_status"] = "REVIEW"
            elif selected_class in (["box_normal", "box_dent", "box_tear", "box_wet"] if getattr(self.engine, "supervised", None) is not None else REVIEW_CLASSES):
                it["confirmed_class"] = selected_class
                it["review_status"] = "HUMAN_CONFIRMED"
            else:
                raise ValueError(f"Unsupported class: {selected_class}")
            it["reviewer"] = reviewer
            it["notes"] = notes
            it["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._persist()
            return dict(it)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            confirmed = Counter(it["confirmed_class"] for it in self.items if it["confirmed_class"])
            tiers = Counter(it["candidate_tier"] for it in self.items)
            ai_conds = Counter(it.get("ai_condition", "UNANALYZED") for it in self.items)
            ai_classes = Counter(it.get("ai_class", "") for it in self.items if it.get("ai_condition") != "UNANALYZED")
            dataset_totals = {c: (72 if c == "bag_normal" else 0) + confirmed[c] for c in FIVE_CLASSES}
            return {
                "total_new_box_images": len(self.items),
                "human_confirmed_count": sum(1 for it in self.items if it["review_status"] == "HUMAN_CONFIRMED"),
                "pending_review_count": sum(1 for it in self.items if it["review_status"] == "REVIEW"),
                "box_normal_candidates_count": sum(1 for it in self.items if it["suggested_candidate"] == "box_normal"),
                "ai_condition_counts": dict(ai_conds),
                "ai_class_counts": dict(ai_classes),
                "candidate_tiers": dict(tiers),
                "confirmed_by_class_in_new_141": {c: confirmed[c] for c in FIVE_CLASSES + ["box_wet"]},
                "confirmed_orientation_count": confirmed["box_orientation"],
                "project_wide_confirmed_5class_counts": dataset_totals,
                "supported_classes": ["box_normal", "box_dent", "box_tear", "box_wet"] if getattr(self.engine, "supervised", None) is not None else REVIEW_CLASSES,
            }
