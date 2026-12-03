"""동영상에서 이미지 프레임 추출.

사용법:
  raw_data/videos/<클래스>/<택배ID>/clip.MOV   (권장: 택배ID 폴더)
  raw_data/videos/<클래스>/clip.MOV          (택배ID = 파일명)

  python scripts/extract_frames.py --every-sec 0.5 --max-frames 40

추출 프레임은 raw_data/<클래스>/<택배ID>/<동영상명>_f0001.jpg 로 저장된다.
(원본 동영상은 수정/삭제하지 않음. 동일 택배ID 폴더로 들어가므로 데이터 분리 시 같은 그룹으로 묶인다)
이미 추출된 프레임은 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from common import CLASS_NAMES, RAW_DIR, REVIEW_FOLDER, VIDEO_EXTS


def extract(video: Path, out_dir: Path, every_sec: float, max_frames: int, min_sharpness: float) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[WARN] 동영상을 열 수 없음: {video}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * every_sec)))
    out_dir.mkdir(parents=True, exist_ok=True)
    idx, saved = 0, 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
            if sharp >= min_sharpness:
                out = out_dir / f"{video.stem}_f{saved + 1:04d}.jpg"
                if not out.exists():
                    cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
        idx += 1
    cap.release()
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", type=Path, default=RAW_DIR / "videos")
    ap.add_argument("--out-root", type=Path, default=RAW_DIR, help="추출 프레임 저장 루트 (미리보기 시 results/video_frames 등 지정)")
    ap.add_argument("--every-sec", type=float, default=0.5, help="몇 초마다 1프레임 추출")
    ap.add_argument("--max-frames", type=int, default=40, help="동영상 1개당 최대 프레임 수")
    ap.add_argument("--min-sharpness", type=float, default=20.0, help="Laplacian 분산 최소값(모션블러 프레임 제외)")
    args = ap.parse_args()

    vids = [p for p in args.videos_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS]
    if not vids:
        print(f"동영상 없음: {args.videos_dir}  (raw_data/videos/<클래스>/<택배ID>/*.MOV 형식으로 넣으세요)")
        return
    total = 0
    for v in sorted(vids):
        rel = v.relative_to(args.videos_dir).parts
        cls = rel[0]
        if cls not in CLASS_NAMES and cls != REVIEW_FOLDER:
            print(f"[SKIP] 클래스 폴더가 아님: {v}")
            continue
        parcel_id = rel[1] if len(rel) >= 3 else f"video_{v.stem}"
        out_dir = args.out_root / cls / parcel_id
        n = extract(v, out_dir, args.every_sec, args.max_frames, args.min_sharpness)
        total += n
        print(f"{v} -> {out_dir} : {n} frames")
    print(f"총 {total} 프레임 추출")


if __name__ == "__main__":
    main()
