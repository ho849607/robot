"""ParcelVision v2 — 실시간 택배 인식 (OpenCV + 기존 YOLO 실험 가중치).

현재 상태: 객체(택배) 인식 모델만 학습됨. 정상/불량 판별 모델은 없음.
  - 객체 인식 Bounding Box : 파란색
  - 판별 상태(UNVERIFIED)   : 노란색
  - 초록/빨강은 검증된 정상·불량 모델 + v2/models/condition_model_verified.json 이
    존재하고 "verified": true 일 때만 사용 (현재 없음 → 절대 사용 안 함)

로봇팔 연동용 JSON (픽셀 좌표 전용, 로봇을 움직이지 않음):
  {object_id, class, confidence, bbox, center_x, center_y,
   coordinate_system: "image_pixel", condition: "UNVERIFIED", robot_ready: false}

사용법:
  # MacBook 내장 카메라 (기본 index 0, AVFoundation)
  .venv/bin/python v2/scripts/parcel_realtime.py --camera 0
  # 화면 없이 N 프레임만 테스트 + JSON/스냅샷 저장
  .venv/bin/python v2/scripts/parcel_realtime.py --camera 0 --no-gui --max-frames 60
  # 이미지 파일/폴더
  .venv/bin/python v2/scripts/parcel_realtime.py --source v2/new_inference_inputs
  # 동영상 파일 스트림
  .venv/bin/python v2/scripts/parcel_realtime.py --video raw_data/videos/bag_normal/IMG_8218.mp4 --no-gui
키: q/ESC 종료, s 스냅샷, SPACE 일시정지
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
ROOT = V2.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_WEIGHTS = V2 / "models" / "parcel_detector_experimental_best.pt"
CONDITION_FLAG = V2 / "models" / "condition_model_verified.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

BLUE = (255, 0, 0)      # BGR: 객체 인식
YELLOW = (0, 255, 255)  # BGR: 미판정
GREEN = (0, 200, 0)     # 검증된 정상 (현재 비활성)
RED = (0, 0, 255)       # 검증된 불량 (현재 비활성)
NORMAL = {"bag_normal", "box_normal"}
DEFECT = {"bag_tear", "box_dent", "box_tear"}


class ParcelVisionError(RuntimeError):
    pass


def condition_model_verified() -> bool:
    """정상·불량 모델이 별도 학습·독립 검증된 경우에만 True. 현재 파일 없음 → False."""
    try:
        return bool(json.loads(CONDITION_FLAG.read_text(encoding="utf-8")).get("verified") is True)
    except Exception:
        return False


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def load_model(weights: Path):
    if not weights.is_file():
        raise ParcelVisionError(f"WEIGHTS_NOT_FOUND: {weights}")
    from ultralytics import YOLO
    try:
        return YOLO(str(weights))
    except Exception as e:  # 손상된 가중치
        raise ParcelVisionError(f"WEIGHTS_LOAD_FAILED: {weights} ({e.__class__.__name__}: {e})")


def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise ParcelVisionError(f"IMAGE_NOT_FOUND: {path}")
    if path.suffix.lower() in {".heic", ".heif"}:
        from PIL import Image, ImageOps
        import pillow_heif
        pillow_heif.register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    raw = np.fromfile(str(path), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if frame is None:
        raise ParcelVisionError(f"IMAGE_DECODE_FAILED: {path}")
    return frame


def detect(model, frame: np.ndarray, conf: float, device: str, imgsz: int = 640):
    t0 = time.perf_counter()
    result = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    infer_ms = (time.perf_counter() - t0) * 1000.0
    verified = condition_model_verified()
    objects = []
    for i, b in enumerate(result.boxes):
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        name = str(result.names[int(b.cls)])
        score = float(b.conf)
        if verified and name in NORMAL:
            condition = "NORMAL"
        elif verified and name in DEFECT:
            condition = "DEFECT"
        else:
            condition = "UNVERIFIED"
        objects.append({
            "object_id": i,
            "class": name,
            "confidence": round(score, 4),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "center_x": round((x1 + x2) / 2, 1),
            "center_y": round((y1 + y2) / 2, 1),
            "coordinate_system": "image_pixel",
            "condition": condition,
            "robot_ready": False,
        })
    return objects, infer_ms


def draw(frame: np.ndarray, objects: list[dict], fps: float | None, source: str) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    s = max(0.5, min(w, h) / 1000.0)
    lw = max(2, int(3 * s))
    font = cv2.FONT_HERSHEY_SIMPLEX
    bar = int(40 * s) + 10
    cv2.rectangle(vis, (0, 0), (w, bar), (30, 30, 30), -1)
    status = "UNVERIFIED (condition model not trained)" if not condition_model_verified() else "VERIFIED CONDITION MODEL"
    hud = f"Parcels: {len(objects)}" + (f" | FPS: {fps:.1f}" if fps is not None else "") + f" | {status} | EXPERIMENTAL"
    cv2.putText(vis, hud, (10, int(bar * 0.68)), font, 0.62 * s, YELLOW, 2, cv2.LINE_AA)
    for o in objects:
        x1, y1, x2, y2 = (int(round(v)) for v in o["bbox"])
        cx, cy = int(round(o["center_x"])), int(round(o["center_y"]))
        box_color = {"NORMAL": GREEN, "DEFECT": RED}.get(o["condition"], BLUE)
        status_color = {"NORMAL": GREEN, "DEFECT": RED}.get(o["condition"], YELLOW)
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, lw)
        arm = max(10, int(14 * s))
        cv2.line(vis, (cx - arm, cy), (cx + arm, cy), box_color, lw)
        cv2.line(vis, (cx, cy - arm), (cx, cy + arm), box_color, lw)
        cv2.circle(vis, (cx, cy), max(4, lw + 1), YELLOW, -1)
        l1 = f"#{o['object_id']} {o['class']} {o['confidence']:.2f}  C=({cx},{cy})px"
        l2 = f"STATUS: {o['condition']}"
        (t1w, t1h), _ = cv2.getTextSize(l1, font, 0.6 * s, 2)
        (t2w, t2h), _ = cv2.getTextSize(l2, font, 0.6 * s, 2)
        ty = y1 - 10 if y1 - (t1h + t2h + 26) > bar + 6 else max(bar + t1h + 10, y1 + t1h + 12)
        tx = max(4, min(x1, w - max(t1w, t2w) - 12))
        cv2.rectangle(vis, (tx, ty - t1h - 8), (tx + t1w + 10, ty + 6), box_color, -1)
        cv2.putText(vis, l1, (tx + 5, ty), font, 0.6 * s, (255, 255, 255), 2, cv2.LINE_AA)
        ty2 = ty + t2h + 16
        cv2.rectangle(vis, (tx, ty2 - t2h - 8), (tx + t2w + 10, ty2 + 6), status_color, -1)
        cv2.putText(vis, l2, (tx + 5, ty2), font, 0.6 * s, (0, 0, 0), 2, cv2.LINE_AA)
    return vis


def frame_record(objects, source, w, h, infer_ms, fps=None, frame_index=None):
    rec = {
        "schema_version": "robot_handoff_v1",
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "source": source,
        "image_width": w,
        "image_height": h,
        "inference_ms": round(infer_ms, 2),
        "parcel_count": len(objects),
        "objects": objects,
        "calibration": "NOT_IMPLEMENTED (pixel -> robot coordinates requires camera calibration)",
    }
    if fps is not None:
        rec["fps"] = round(fps, 2)
    if frame_index is not None:
        rec["frame_index"] = frame_index
    return rec


def open_camera(index: int):
    sys_name = platform.system()
    if sys_name == "Darwin":
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    elif sys_name == "Windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    cap = None
    for be in backends:
        cand = cv2.VideoCapture(index, be) if be != cv2.CAP_ANY else cv2.VideoCapture(index)
        if cand.isOpened():
            cap = cand
            break
        cand.release()
    if cap is None or not cap.isOpened():
        raise ParcelVisionError(
            f"CAMERA_NOT_AVAILABLE: index={index}. OS 카메라 권한 설정(Windows: 설정>개인 정보 및 보안>카메라 / "
            "macOS: 시스템 설정>개인정보 보호 및 보안>카메라) 및 카메라 연결을 확인하세요."
        )
    # 첫 프레임 확인 (권한 거부 시 열려도 프레임이 안 들어옴)
    for _ in range(30):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return cap, frame
        time.sleep(0.05)
    cap.release()
    raise ParcelVisionError(f"CAMERA_FRAME_READ_FAILED: index={index} (권한 또는 장치 점유 확인)")


def run_stream(model, args, out_dir: Path) -> dict:
    if args.camera is not None:
        cap, first = open_camera(args.camera)
        source = f"camera:{args.camera}"
    else:
        if not args.video.is_file():
            raise ParcelVisionError(f"VIDEO_NOT_FOUND: {args.video}")
        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise ParcelVisionError(f"VIDEO_OPEN_FAILED: {args.video}")
        ok, first = cap.read()
        if not ok:
            raise ParcelVisionError(f"VIDEO_EMPTY: {args.video}")
        source = f"video:{args.video.name}"
    jsonl = (out_dir / "detections.jsonl").open("w", encoding="utf-8")
    writer = None
    n, n_det, fps_hist, last_vis = 0, 0, [], None
    paused = False
    frame = first
    t_prev = time.perf_counter()
    try:
        while True:
            if not paused:
                if n > 0:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                objects, infer_ms = detect(model, frame, args.conf, args.device)
                now = time.perf_counter()
                fps = 1.0 / max(now - t_prev, 1e-6)
                t_prev = now
                fps_hist.append(fps)
                n += 1
                n_det += bool(objects)
                h, w = frame.shape[:2]
                rec = frame_record(objects, source, w, h, infer_ms, fps, n)
                jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jsonl.flush()
                if args.print_json:
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                last_vis = draw(frame, objects, fps, source)
                if args.save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_dir / "stream.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 max(5.0, min(30.0, cap.get(cv2.CAP_PROP_FPS) or 15.0)), (w, h))
                    writer.write(last_vis)
                if n == 1 or (objects and not (out_dir / "first_detection.jpg").exists()):
                    cv2.imwrite(str(out_dir / ("first_frame.jpg" if n == 1 else "first_detection.jpg")), last_vis)
                    if n == 1 and objects:
                        cv2.imwrite(str(out_dir / "first_detection.jpg"), last_vis)
            if not args.no_gui and last_vis is not None:
                cv2.imshow("ParcelVision v2 realtime  [q]quit [s]snapshot [SPACE]pause", last_vis)
                k = cv2.waitKey(1 if not paused else 30) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord(" "):
                    paused = not paused
                if k == ord("s"):
                    p = out_dir / f"snapshot_{datetime.now():%H%M%S}.jpg"
                    cv2.imwrite(str(p), last_vis)
                    print(f"snapshot: {p}")
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        cap.release()
        jsonl.close()
        if writer is not None:
            writer.release()
        if last_vis is not None:
            cv2.imwrite(str(out_dir / "last_frame.jpg"), last_vis)
        if not args.no_gui:
            cv2.destroyAllWindows()
    fps_steady = fps_hist[1:] or fps_hist
    summary = {
        "source": source,
        "frames": n,
        "frames_with_detection": n_det,
        "mean_fps": round(float(np.mean(fps_steady)), 2) if fps_steady else None,
        "device": args.device,
        "weights": str(args.weights),
        "outputs": {"jsonl": str(out_dir / "detections.jsonl"), "last_frame": str(out_dir / "last_frame.jpg")},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_images(model, args, out_dir: Path) -> dict:
    src = args.source
    if not src.exists():
        raise ParcelVisionError(f"SOURCE_NOT_FOUND: {src}")
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ParcelVisionError(f"NO_IMAGES_IN_SOURCE: {src}")
    records, errors = [], []
    with (out_dir / "detections.jsonl").open("w", encoding="utf-8") as jf:
        for p in files:
            try:
                frame = read_image(p)
            except ParcelVisionError as e:
                errors.append({"file": p.name, "error": str(e)})
                continue
            objects, ms = detect(model, frame, args.conf, args.device)
            h, w = frame.shape[:2]
            rec = frame_record(objects, p.name, w, h, ms)
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records.append(rec)
            ok_e, buf = cv2.imencode(".jpg", draw(frame, objects, None, p.name))
            if ok_e:
                (out_dir / f"{p.stem}.jpg").write_bytes(buf.tobytes())
            if args.print_json:
                print(json.dumps(rec, ensure_ascii=False))
    summary = {"images": len(files), "processed": len(records), "errors": errors,
               "with_detection": sum(1 for r in records if r["objects"])}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--camera", type=int, help="카메라 index (내장/기본 웹캠 = 0)")
    g.add_argument("--video", type=Path)
    g.add_argument("--source", type=Path, help="이미지 파일 또는 폴더")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=None, help="mps / cpu / 0 (기본 자동)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--print-json", action="store_true", help="프레임별 로봇 JSON 을 stdout 출력")
    args = ap.parse_args(argv)
    args.device = pick_device(args.device)
    mode = "camera" if args.camera is not None else "video" if args.video else "images"
    out_dir = args.out or (V2 / "realtime_runs" / f"{mode}_{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = load_model(args.weights)
        summary = run_images(model, args, out_dir) if mode == "images" else run_stream(model, args, out_dir)
        summary["status"] = "OK"
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except ParcelVisionError as e:
        err = {"status": "ERROR", "error": str(e), "mode": mode, "time": datetime.now().isoformat(timespec="seconds")}
        (out_dir / "error.json").write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
