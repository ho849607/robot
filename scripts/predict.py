"""ParcelVision 택배 이미지 추론 및 시각화 스크립트 (predict.py).

시각화 및 판정 규칙:
  - 정상 택배 (bag_normal, box_normal)            : 초록색 Bounding Box
  - 불량 택배 (bag_tear, box_dent, box_tear)      : 빨간색 Bounding Box
  - 클래스 이름 및 Confidence Score 표시
  - 판정이 불확실한 경우(conf < --review-conf, 정상/불량 다중 충돌, 1단계 parcel 전용 가중치 사용)
    또는 아무 객체도 검출되지 않은 경우              : 상단 경고 배너 + REVIEW 표시 (임의 정상 통과 방지)
  - 분석 결과 이미지를 results/predictions/ 에 저장하고 요약 CSV/JSON 기록
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2

from common import (IMAGE_EXTS, MODELS_DIR, RESULTS_DIR, is_defect, is_normal,
                    load_image, pil_to_bgr, select_device, write_csv, write_json)

COLOR_NORMAL = (0, 200, 0)     # 초록색 (BGR)
COLOR_DEFECT = (0, 0, 235)     # 빨간색 (BGR)
COLOR_REVIEW = (0, 165, 255)   # 주황색 (BGR)


def collect_sources(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    return sorted([p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def resolve_weights(user_weights: Path | None) -> Path:
    if user_weights and user_weights.exists():
        return user_weights
    for candidate in [
        MODELS_DIR / "best.pt",
        MODELS_DIR / "parcelvision_v1_best.pt",
        MODELS_DIR / "parcel_detector_best.pt",
    ]:
        if candidate.exists():
            return candidate
    raise SystemExit(
        "학습된 모델(models/best.pt 또는 models/parcel_detector_best.pt)이 아직 없습니다.\n"
        "먼저 데이터를 확보하여 train.py (또는 Colab 노트북)로 학습을 완료한 뒤 predict.py 를 실행하세요."
    )


def decide_and_draw(img, res, review_conf: float):
    vis = img.copy()
    h, w = vis.shape[:2]
    lw = max(3, min(w, h) // 220)
    fs = max(0.7, min(w, h) / 1100.0)

    dets = []
    for b in res.boxes:
        cid = int(b.cls)
        cname = str(res.names[cid])
        conf = float(b.conf)
        x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
        dets.append({"class_id": cid, "class_name": cname, "conf": conf, "box": [x1, y1, x2, y2]})

    dets.sort(key=lambda d: d["conf"], reverse=True)

    # 최종 판정(decision) 결정: DEFECT / NORMAL / REVIEW
    if not dets:
        decision = "REVIEW"
        reason = "NO_DETECTION"
    else:
        has_def = any(is_defect(d["class_name"]) and d["conf"] >= review_conf for d in dets)
        has_low_def = any(is_defect(d["class_name"]) and d["conf"] < review_conf for d in dets)
        only_stage1 = all(d["class_name"] == "parcel" for d in dets)
        top = dets[0]

        if only_stage1:
            # 1단계 소포 위치 인식 모델만 사용된 경우 파손 여부는 미판정이므로 REVIEW 표시
            decision = "REVIEW"
            reason = "STAGE1_PARCEL_ONLY_NO_DEFECT_CLASSIFIER"
        elif has_def:
            decision = "DEFECT"
            reason = "HIGH_CONF_DEFECT"
        elif has_low_def or top["conf"] < review_conf:
            decision = "REVIEW"
            reason = f"LOW_CONFIDENCE({top['conf']:.2f}<{review_conf})"
        elif is_normal(top["class_name"]):
            decision = "NORMAL"
            reason = "HIGH_CONF_NORMAL"
        else:
            decision = "REVIEW"
            reason = "UNKNOWN_CLASS"

    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cname = d["class_name"]
        conf = d["conf"]
        if is_defect(cname):
            color = COLOR_DEFECT
        elif is_normal(cname) and conf >= review_conf:
            color = COLOR_NORMAL
        else:
            color = COLOR_REVIEW

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, lw)
        label = f"{cname} {conf:.2f}" + (" [REVIEW]" if conf < review_conf or cname == "parcel" else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        ty = max(th + 10, y1 - 8)
        cv2.rectangle(vis, (x1, ty - th - 10), (x1 + tw + 12, ty + 4), color, -1)
        cv2.putText(vis, label, (x1 + 6, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)

    if decision == "REVIEW":
        banner = f"REVIEW REQUIRED ({reason})"
        cv2.rectangle(vis, (0, 0), (w, int(54 * fs + 20)), COLOR_REVIEW, -1)
        cv2.putText(vis, banner, (16, int(38 * fs + 10)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.05, (0, 0, 0), 3)

    top_det = dets[0] if dets else {"class_name": "", "conf": 0.0}
    return vis, {
        "decision": decision,
        "reason": reason,
        "num_detections": len(dets),
        "top_class": top_det["class_name"],
        "top_conf": round(top_det["conf"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="추론할 이미지 파일 또는 폴더 (HEIC/JPG/PNG 지원)")
    ap.add_argument("--weights", type=Path, default=None, help="모델 가중치 경로 (기본: models/best.pt)")
    ap.add_argument("--conf", type=float, default=0.25, help="최소 검출 임계값")
    ap.add_argument("--review-conf", type=float, default=0.55, help="이 값 미만이면 정상 통과 대신 REVIEW 표시")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "predictions")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    weights = resolve_weights(args.weights)
    files = collect_sources(args.source)
    if not files:
        raise SystemExit(f"추론할 이미지가 없습니다: {args.source}")

    hw = select_device()
    device = args.device if args.device is not None else hw["device"]
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for p in files:
        bgr = pil_to_bgr(load_image(p))
        res = model.predict(bgr, conf=args.conf, device=device, verbose=False)[0]
        vis, info = decide_and_draw(bgr, res, review_conf=args.review_conf)
        out_img = args.out_dir / f"{p.stem}_pred.jpg"
        cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 93])
        row = {"source": str(p), "output_image": str(out_img), **info}
        summary_rows.append(row)
        print(f"{p.name:28s} -> {info['decision']:7s} | top={info['top_class'] or 'NONE':12s} ({info['top_conf']:.2f}) | {info['reason']}")

    write_csv(args.out_dir / "predictions.csv", summary_rows)
    write_json(args.out_dir / "predictions.json", {
        "predicted_at": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights),
        "review_conf": args.review_conf,
        "results": summary_rows,
    })
    print(f"추론 결과 저장 완료 ({len(summary_rows)}장): {args.out_dir}")


if __name__ == "__main__":
    main()
