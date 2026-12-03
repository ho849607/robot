"""OpenCV 기반 택배 사진 업로드 및 실시간 카메라 YOLO 추론 도구 (opencv_infer.py).

표시 항목 (택배 인식 시):
  - 초록색 Bounding Box (정상/소포 객체: (0, 220, 0) / 향후 불량 클래스 검출 시 빨간색)
  - Confidence Score (예: Conf: 0.91)
  - 중심점 X/Y 픽셀 좌표 (예: Center: (768, 594) px + 중심 십자선/마커 표시)

지원 모드:
  1. 사진 파일/폴더 추론 : python scripts/opencv_infer.py --image raw_data/bag_normal/IMG_8076.jpeg [--show]
  2. 파일 선택창 업로드  : python scripts/opencv_infer.py --upload
  3. 실시간 카메라 추론  : python scripts/opencv_infer.py --camera 0
  4. 동영상 스트림 추론  : python scripts/opencv_infer.py --video raw_data/videos/bag_normal/IMG_8218.mp4 --save-video
  5. 브라우저 사진 업로드: python scripts/opencv_infer.py --web --port 8780
"""
from __future__ import annotations

import argparse
import base64
import json
import platform
import subprocess
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from common import (IMAGE_EXTS, MODELS_DIR, RESULTS_DIR, is_defect, load_image,
                    pil_to_bgr, select_device, write_csv, write_json)

import cv2
import numpy as np

COLOR_GREEN = (0, 220, 0)       # 택배 인식 초록색 Bounding Box (BGR)
COLOR_RED = (0, 0, 235)         # 향후 5클래스 불량 검출 시 빨간색
COLOR_CROSSHAIR = (0, 255, 255) # 중심점 십자 마커 보조색


def resolve_inference_weights(user_weights: Path | None) -> tuple[Path, bool]:
    """가중치 경로와 실험용 모델 여부(is_experimental)를 반환."""
    if user_weights:
        if not user_weights.exists():
            raise SystemExit(f"지정한 가중치 파일이 없습니다: {user_weights}")
        is_exp = "exp" in user_weights.name.lower() or "experimental" in str(user_weights).lower()
        return user_weights, is_exp

    candidates = [
        (MODELS_DIR / "best.pt", False),
        (MODELS_DIR / "parcelvision_v1_best.pt", False),
        (MODELS_DIR / "parcel_detector_best.pt", False),
        (MODELS_DIR / "experimental" / "parcel_detector_exp_v1.pt", True),
    ]
    for path, is_exp in candidates:
        if path.exists():
            return path, is_exp
    raise SystemExit(
        "사용 가능한 학습 가중치가 없습니다. 먼저 실험 학습을 실행하세요:\n"
        "  .venv/bin/python scripts/train.py --task parcel --experimental --epochs 50 --imgsz 640 --batch 4"
    )


def pick_file_dialog() -> Path | None:
    """운영체제 파일 선택 대화상자로 업로드할 사진을 선택."""
    if platform.system() == "Darwin":
        script = (
            'POSIX path of (choose file with prompt "추론할 택배 사진을 선택하세요" '
            'of type {"public.image", "public.heic", "jpg", "jpeg", "png"})'
        )
        try:
            out = subprocess.check_output(["osascript", "-e", script], text=True, stderr=subprocess.DEVNULL).strip()
            if out:
                return Path(out)
        except Exception:
            return None
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        f = filedialog.askopenfilename(
            title="추론할 택배 사진 선택",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.heic *.HEIC")],
        )
        root.destroy()
        return Path(f) if f else None
    except Exception:
        return None


def draw_parcel_detections(frame: np.ndarray, result, is_experimental: bool = True,
                           fps: float | None = None) -> tuple[np.ndarray, list[dict]]:
    """초록색 Bounding Box, Confidence Score, 중심점 (X, Y) 픽셀 좌표 및 십자 마커를 화면에 렌더링."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    lw = max(2, min(w, h) // 260)
    fs = max(0.55, min(w, h) / 1250.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    detections = []
    for b in result.boxes:
        cid = int(b.cls)
        cname = str(result.names[cid])
        conf = float(b.conf)
        x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
        cx = int(round((x1 + x2) / 2.0))
        cy = int(round((y1 + y2) / 2.0))
        bw_px, bh_px = x2 - x1, y2 - y1

        color = COLOR_RED if is_defect(cname) else COLOR_GREEN

        # 1) 초록색 Bounding Box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, lw + 1)

        # 2) 중심점 (cx, cy) 픽셀 마커 (십자선 + 원형 타깃)
        arm = max(12, min(bw_px, bh_px) // 16)
        cv2.line(vis, (cx - arm, cy), (cx + arm, cy), color, lw)
        cv2.line(vis, (cx, cy - arm), (cx, cy + arm), color, lw)
        cv2.circle(vis, (cx, cy), max(5, lw * 2), COLOR_CROSSHAIR, -1)
        cv2.circle(vis, (cx, cy), max(7, lw * 2 + 2), color, lw)

        # 중심점 옆 픽셀 좌표 라벨
        c_txt = f"({cx}, {cy}) px"
        (ctw, cth), _ = cv2.getTextSize(c_txt, font, fs * 0.9, 2)
        tx = min(max(8, cx + 10), max(8, w - ctw - 12))
        ty = min(max(cth + 10, cy - 10), h - 10)
        cv2.rectangle(vis, (tx - 4, ty - cth - 6), (tx + ctw + 6, ty + 6), (20, 20, 20), -1)
        cv2.putText(vis, c_txt, (tx, ty), font, fs * 0.9, COLOR_CROSSHAIR, 2, cv2.LINE_AA)

        # 3) 상단 태그: 클래스 + Confidence Score + Center X/Y
        header = f"{cname} | Conf: {conf:.2f} | Center: ({cx}, {cy}) px"
        (tw, th), _ = cv2.getTextSize(header, font, fs, 2)
        hy = y1 - 8 if y1 - th - 16 > 40 else min(h - 8, y1 + th + 16)
        hx = max(4, min(x1, w - tw - 14))
        cv2.rectangle(vis, (hx, hy - th - 10), (hx + tw + 12, hy + 6), color, -1)
        cv2.putText(vis, header, (hx + 6, hy - 2), font, fs, (0, 0, 0), 2, cv2.LINE_AA)

        detections.append({
            "class_id": cid,
            "class_name": cname,
            "confidence": round(conf, 4),
            "center_x_px": cx,
            "center_y_px": cy,
            "bbox_xyxy_px": [x1, y1, x2, y2],
            "width_px": bw_px,
            "height_px": bh_px,
        })

    # 상단 상태 표시줄 (실험용 모델 표기 및 FPS / 검출 수)
    hud_parts = [f"Detections: {len(detections)}"]
    if fps is not None:
        hud_parts.append(f"FPS: {fps:.1f}")
    if is_experimental:
        hud_parts.append("MODE: EXPERIMENTAL (Stage-1 Parcel Only, No Independent Val)")
    hud = "  |  ".join(hud_parts)
    bar_h = int(32 * fs + 16)
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)
    cv2.putText(vis, hud, (12, int(bar_h * 0.72)), font, fs * 0.82, (220, 255, 220), 2, cv2.LINE_AA)

    return vis, detections


def load_bgr_any(path: Path) -> np.ndarray:
    """HEIC/JPG/PNG 모두 EXIF 회전 보정 후 OpenCV BGR 배열로 로드."""
    return pil_to_bgr(load_image(path))


def run_image_mode(model, device, paths: list[Path], out_dir: Path, conf: float,
                   is_exp: bool, show: bool) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    win = "ParcelVision OpenCV Inference  [u]Upload Photo  [n]Next  [q]Quit"

    i = 0
    while i < len(paths):
        p = paths[i]
        frame = load_bgr_any(p)
        t0 = time.perf_counter()
        res = model.predict(frame, conf=conf, device=device, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        vis, dets = draw_parcel_detections(frame, res, is_experimental=is_exp, fps=1000.0 / max(ms, 1e-3))

        out_img = out_dir / f"{p.stem}_opencv_pred.jpg"
        cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 94])

        if dets:
            for d in dets:
                row = {"source": p.name, "output_image": str(out_img), "inference_ms": round(ms, 2), **d}
                rows.append(row)
                print(
                    f"[검출] {p.name:24s} | {d['class_name']} | Conf={d['confidence']:.3f} "
                    f"| Center=({d['center_x_px']}, {d['center_y_px']}) px | BBox={d['bbox_xyxy_px']} | {ms:.1f} ms"
                )
        else:
            rows.append({
                "source": p.name, "output_image": str(out_img), "inference_ms": round(ms, 2),
                "class_id": "", "class_name": "NONE", "confidence": 0.0,
                "center_x_px": "", "center_y_px": "", "bbox_xyxy_px": "", "width_px": "", "height_px": "",
            })
            print(f"[미검출] {p.name:22s} | {ms:.1f} ms")

        if show:
            sc = min(1.0, 1200 / max(vis.shape[:2]))
            cv2.imshow(win, cv2.resize(vis, None, fx=sc, fy=sc))
            k = cv2.waitKey(0) & 0xFF
            if k == ord("q") or k == 27:
                break
            if k == ord("u"):
                picked = pick_file_dialog()
                if picked and picked.exists():
                    paths.append(picked)
        i += 1

    if show:
        cv2.destroyAllWindows()

    write_csv(out_dir / "opencv_detections.csv", rows)
    write_json(out_dir / "opencv_detections.json", {
        "inferred_at": datetime.now().isoformat(timespec="seconds"),
        "experimental_model": is_exp,
        "device": str(device),
        "conf_threshold": conf,
        "records": rows,
    })
    print(f"사진 추론 결과 저장 완료 ({len(paths)}장): {out_dir}")
    return rows


def run_stream_mode(model, device, source, out_dir: Path, conf: float, is_exp: bool,
                    show: bool, save_video: bool, max_frames: int = 0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(source, int) and platform.system() == "Darwin":
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))

    if not cap.isOpened():
        raise SystemExit(
            f"카메라/비디오 소스를 열 수 없습니다: {source}\n"
            "macOS 터미널/IDE 에 카메라 접근 권한이 허용되어 있는지 확인하거나 --image / --upload 모드를 사용하세요."
        )

    writer = None
    out_video_path = None
    win = "ParcelVision Live Camera  [u]Upload Photo  [s]Snapshot  [SPACE]Pause  [q]Quit"
    paused = False
    frame_idx = 0
    detected_frames = 0
    all_logs = []
    last_vis = None

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            t0 = time.perf_counter()
            res = model.predict(frame, conf=conf, device=device, verbose=False)[0]
            dt = max(time.perf_counter() - t0, 1e-4)
            vis, dets = draw_parcel_detections(frame, res, is_experimental=is_exp, fps=1.0 / dt)
            last_vis = vis

            if dets:
                detected_frames += 1
                top = dets[0]
                all_logs.append({"frame": frame_idx, **top})

            if save_video:
                if writer is None:
                    h, w = vis.shape[:2]
                    fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
                    tag = f"cam{source}" if isinstance(source, int) else Path(source).stem
                    out_video_path = out_dir / f"{tag}_opencv_stream.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps_in, (w, h))
                writer.write(vis)
                if frame_idx == 1 or frame_idx == 8:
                    cv2.imwrite(str(out_dir / f"stream_frame_{frame_idx:04d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 93])

            if max_frames > 0 and frame_idx >= max_frames:
                break

        if show and last_vis is not None:
            sc = min(1.0, 1200 / max(last_vis.shape[:2]))
            cv2.imshow(win, cv2.resize(last_vis, None, fx=sc, fy=sc))
            k = cv2.waitKey(1 if not paused else 30) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("s") and last_vis is not None:
                snap = out_dir / f"snapshot_{datetime.now().strftime('%H%M%S_%f')[:9]}.jpg"
                cv2.imwrite(str(snap), last_vis)
                print(f"스냅샷 저장: {snap}")
            elif k == ord("u"):
                picked = pick_file_dialog()
                if picked and picked.exists():
                    run_image_mode(model, device, [picked], out_dir, conf, is_exp, show=True)

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    summary = {
        "source": str(source),
        "total_frames": frame_idx,
        "frames_with_detection": detected_frames,
        "output_video": str(out_video_path) if out_video_path else None,
        "sample_detections": all_logs[:10],
    }
    write_json(out_dir / "stream_summary.json", summary)
    print(f"스트림 추론 완료: 총 {frame_idx}프레임 중 {detected_frames}프레임 검출"
          + (f" -> {out_video_path}" if out_video_path else ""))
    return summary


WEB_HTML = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>ParcelVision OpenCV 사진 업로드 추론</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#0f172a;color:#f8fafc;max-width:980px;margin:24px auto;padding:0 16px}
.card{background:#1e293b;padding:20px;border-radius:12px;border:1px solid #334155;margin-bottom:16px}
.badge{display:inline-block;background:#ca8a04;color:#000;font-weight:700;padding:4px 10px;border-radius:6px;font-size:12px}
input[type=file],button{padding:10px 14px;border-radius:8px;border:1px solid #475569;background:#334155;color:#fff;font-size:14px}
button{background:#16a34a;border-color:#16a34a;font-weight:700;cursor:pointer}
img{max-width:100%;border-radius:8px;border:1px solid #475569;margin-top:12px}
table{width:100%;border-collapse:collapse;margin-top:12px;font-size:14px}
th,td{border-bottom:1px solid #334155;padding:8px;text-align:left}
</style></head><body>
<div class="card">
  <span class="badge">EXPERIMENTAL STAGE-1 PARCEL DETECTOR</span>
  <h2 style="margin:10px 0 6px">ParcelVision OpenCV 사진 업로드 추론</h2>
  <p style="color:#94a3b8;margin:0 0 14px">택배 사진을 업로드하면 OpenCV로 <b>초록색 Bounding Box</b>, <b>Confidence Score</b>, <b>중심점 (X, Y) 픽셀 좌표</b>를 표시합니다.</p>
  <input type="file" id="f" accept=".jpg,.jpeg,.png,.heic">
  <button onclick="run()">업로드 및 추론 실행</button>
</div>
<div id="out" class="card" style="display:none">
  <div id="tbl"></div>
  <img id="im">
</div>
<script>
async function run(){
  const inp=document.getElementById('f');
  if(!inp.files.length){ alert('사진 파일을 선택하세요.'); return; }
  const buf=await inp.files[0].arrayBuffer();
  const res=await fetch('/infer?name='+encodeURIComponent(inp.files[0].name),{method:'POST',body:buf});
  const data=await res.json();
  document.getElementById('out').style.display='block';
  document.getElementById('im').src='data:image/jpeg;base64,'+data.jpg_b64;
  if(!data.detections.length){
    document.getElementById('tbl').innerHTML='<b>검출된 택배 없음</b>';
  }else{
    let h='<table><tr><th>클래스</th><th>Confidence</th><th>중심점 (X, Y) px</th><th>Bounding Box [x1,y1,x2,y2]</th></tr>';
    for(const d of data.detections){
      h+=`<tr><td>${d.class_name}</td><td>${d.confidence.toFixed(3)}</td><td><b>(${d.center_x_px}, ${d.center_y_px}) px</b></td><td>[${d.bbox_xyxy_px.join(', ')}]</td></tr>`;
    }
    document.getElementById('tbl').innerHTML=h+'</table>';
  }
}
</script></body></html>
"""


def run_web_upload(model, device, out_dir: Path, conf: float, is_exp: bool, port: int) -> None:
    import tempfile
    out_dir.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            b = WEB_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            fname = Path(q.get("name", ["upload.jpg"])[0]).name
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with tempfile.NamedTemporaryFile(suffix=Path(fname).suffix or ".jpg", delete=False) as tf:
                tf.write(raw)
                tmp_p = Path(tf.name)
            try:
                frame = load_bgr_any(tmp_p)
                res = model.predict(frame, conf=conf, device=device, verbose=False)[0]
                vis, dets = draw_parcel_detections(frame, res, is_experimental=is_exp)
                save_p = out_dir / f"web_{Path(fname).stem}_pred.jpg"
                cv2.imwrite(str(save_p), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
                _, enc = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
                payload = {"detections": dets, "saved_to": str(save_p), "jpg_b64": base64.b64encode(enc.tobytes()).decode("ascii")}
            finally:
                tmp_p.unlink(missing_ok=True)
            b = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(b)

    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"OpenCV 사진 업로드 웹 서버 실행 중: http://127.0.0.1:{port}  (종료: Ctrl+C)")
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="추론할 이미지 파일 또는 폴더 (HEIC/JPG/JPEG/PNG)")
    src.add_argument("--upload", action="store_true", help="파일 선택 대화상자로 사진 업로드 후 OpenCV 창 표시")
    src.add_argument("--camera", type=int, help="실시간 카메라 인덱스 (예: --camera 0)")
    src.add_argument("--video", type=Path, help="동영상 파일 스트림 추론 (예: IMG_8218.mp4)")
    src.add_argument("--web", action="store_true", help="브라우저 드래그/업로드 기반 OpenCV 추론 UI 실행")

    ap.add_argument("--weights", type=Path, default=None, help="모델 가중치 경로 (미지정 시 정식 -> 실험용 순 자동 선택)")
    ap.add_argument("--conf", type=float, default=0.25, help="검출 최소 Confidence 임계값")
    ap.add_argument("--device", type=str, default=None, help="mps / 0 / cpu (기본: 자동 감지)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "opencv_infer")
    ap.add_argument("--show", action="store_true", help="OpenCV 화면 창(imshow) 표시")
    ap.add_argument("--no-gui", action="store_true", help="카메라/동영상 모드에서 화면 창 없이 파일만 저장")
    ap.add_argument("--save-video", action="store_true", help="카메라/동영상 추론 결과를 MP4로 저장")
    ap.add_argument("--max-frames", type=int, default=0, help="카메라/동영상 최대 처리 프레임 수 (0=전체)")
    ap.add_argument("--port", type=int, default=8780)
    args = ap.parse_args()

    weights, is_exp = resolve_inference_weights(args.weights)
    hw = select_device()
    device = args.device if args.device is not None else hw["device"]
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    print(f"=== ParcelVision OpenCV YOLO 추론 ===")
    print(f"  가중치 : {weights} ({'EXPERIMENTAL - 실험용' if is_exp else 'PRODUCTION'})")
    print(f"  디바이스: {device} ({hw['name']})")

    from ultralytics import YOLO
    model = YOLO(str(weights))

    if args.upload:
        picked = pick_file_dialog()
        if not picked:
            print("선택된 파일이 없어 종료합니다.")
            return
        run_image_mode(model, device, [picked], args.out_dir, args.conf, is_exp, show=True)
    elif args.image:
        files = [args.image] if args.image.is_file() else sorted(
            [p for p in args.image.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )
        if not files:
            raise SystemExit(f"추론할 이미지 파일이 없습니다: {args.image}")
        run_image_mode(model, device, files, args.out_dir, args.conf, is_exp, show=args.show)
    elif args.camera is not None:
        run_stream_mode(model, device, args.camera, args.out_dir, args.conf, is_exp,
                        show=not args.no_gui, save_video=args.save_video, max_frames=args.max_frames)
    elif args.video:
        run_stream_mode(model, device, args.video, args.out_dir, args.conf, is_exp,
                        show=args.show and not args.no_gui, save_video=True, max_frames=args.max_frames)
    elif args.web:
        run_web_upload(model, device, args.out_dir, args.conf, is_exp, args.port)


if __name__ == "__main__":
    main()
