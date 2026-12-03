"""신규 골판지 상자 이미지 141장 전체 추론 + 학습/독립 그룹 구분 분석.

- 입력: v2/new_inference_inputs/*.jpg (개인정보 마스킹 완료본, Codex 생성)
- 정답 박스: v2/reports/manifest.csv 의 bbox_xyxy (auto CV + assistant 시각 보정, 사람 확정 아님)
- 그룹:
    TRAINED            : 실험 학습에 실제 사용된 이미지 (box_001, EXPERIMENTAL_ONLY)
    SAME_PARCEL_HOLD   : 학습엔 미사용이나 학습 택배(box_001)와 동일 실물 → 독립 아님
    INDEPENDENT        : 학습에 쓰이지 않은 다른 실물 택배 (box_002, box_003). args.yaml val=false
                         이므로 학습 중 검증/모델 선택에도 사용되지 않음
- 판정: IoU>=0.5 매칭=TP, 정답 박스 미매칭=MISS(미검출), 매칭 안 된 예측=FALSE_POSITIVE(오검출)
- 기존 Codex 결과 v2/inference_new/detections.jsonl 과 박스 일치 여부 교차 검증 (재사용 확인)
결과: v2/inference_v2_full/ (이미지, per_image.csv, detections.jsonl, summary.json, report.md)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parcel_realtime import V2, DEFAULT_WEIGHTS, detect, draw, frame_record, load_model, pick_device  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

IN_DIR = V2 / "new_inference_inputs"
OUT = V2 / "inference_v2_full"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def group_of(r):
    if r["parcel_id"] == "box_001":
        return "TRAINED" if r["eligibility"] == "EXPERIMENTAL_ONLY" else "SAME_PARCEL_HOLD"
    return "INDEPENDENT"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    (OUT / "misses").mkdir(exist_ok=True)
    (OUT / "false_positives").mkdir(exist_ok=True)
    manifest = {r["uid"]: r for r in csv.DictReader(open(V2 / "reports/manifest.csv", encoding="utf-8-sig"))
                if r["source"] == "new"}
    prev = {}
    pj = V2 / "inference_new/detections.jsonl"
    if pj.exists():
        for line in pj.open():
            d = json.loads(line)
            prev[Path(d["source"]).stem] = [o["bbox_xyxy_px"] for o in d["objects"]]

    device = pick_device(None)
    model = load_model(DEFAULT_WEIGHTS)
    files = sorted(IN_DIR.glob("*.jpg"))
    detect(model, cv2.imread(str(files[0])), 0.25, device)  # warm-up (시간 측정 제외)
    rows, prev_match = [], []
    with (OUT / "detections.jsonl").open("w", encoding="utf-8") as jf:
        for p in files:
            uid = p.stem
            m = manifest[uid]
            frame = cv2.imread(str(p))
            objects, ms = detect(model, frame, 0.25, device)
            h, w = frame.shape[:2]
            rec = frame_record(objects, p.name, w, h, ms)
            grp = group_of(m)
            rec.update(parcel_id=m["parcel_id"], eval_group=grp, gt_label_status="assistant_reviewed_not_human_adjudicated")
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            gt = json.loads(m["bbox_xyxy"])
            preds = sorted(objects, key=lambda o: -o["confidence"])
            best_iou, matched = 0.0, None
            for o in preds:
                v = iou(gt, o["bbox"])
                if v > best_iou:
                    best_iou, matched = v, o
            tp = matched is not None and best_iou >= 0.5
            n_fp = len(preds) - (1 if tp else 0)
            outcome = "TP" if tp and n_fp == 0 else "TP+FP" if tp else ("MISS" if not preds else "MISS+FP")
            vis = draw(frame, objects, None, p.name)
            cv2.rectangle(vis, tuple(map(int, gt[:2])), tuple(map(int, gt[2:])), (200, 200, 200), 2)
            cv2.putText(vis, f"[{grp}] {m['parcel_id']} GT(gray) IoU={best_iou:.2f} {outcome}", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imwrite(str(OUT / "images" / p.name), vis)
            if not tp:
                cv2.imwrite(str(OUT / "misses" / p.name), vis)
            if n_fp:
                cv2.imwrite(str(OUT / "false_positives" / p.name), vis)
            if uid in prev:
                pb = prev[uid]
                same = len(pb) == len(objects) and all(
                    iou(a, b["bbox"]) > 0.98 for a, b in zip(sorted(pb), sorted(objects, key=lambda o: o["bbox"])))
                prev_match.append(same)
            top = preds[0] if preds else None
            rows.append({
                "uid": uid, "original_name": m["name"], "parcel_id": m["parcel_id"], "eval_group": grp,
                "manifest_split": m["split"], "eligibility": m["eligibility"], "detected": int(bool(preds)),
                "num_detections": len(preds), "top_confidence": top["confidence"] if top else "",
                "bbox_xyxy": json.dumps(top["bbox"]) if top else "", "center_x": top["center_x"] if top else "",
                "center_y": top["center_y"] if top else "", "gt_bbox_xyxy": json.dumps(gt),
                "best_iou": round(best_iou, 4), "outcome": outcome, "false_positives": n_fp,
                "inference_ms": round(ms, 2), "condition": "UNVERIFIED",
            })
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["eval_group"]].append(r)
        groups[f"{r['eval_group']}::{r['parcel_id']}"].append(r)
    def stats(rs):
        n = len(rs)
        tp = sum(r["outcome"].startswith("TP") for r in rs)
        fp = sum(r["false_positives"] for r in rs)
        det = sum(r["detected"] for r in rs)
        ious = [r["best_iou"] for r in rs if r["outcome"].startswith("TP")]
        confs = [r["top_confidence"] for r in rs if r["top_confidence"] != ""]
        return {"images": n, "detected_images": det, "no_detection_images": n - det,
                "tp_iou50": tp, "miss_iou50": n - tp, "false_positive_boxes": fp,
                "recall_iou50_vs_assistant_gt": round(tp / n, 4) if n else None,
                "precision_iou50_vs_assistant_gt": round(tp / (tp + fp), 4) if tp + fp else None,
                "mean_iou_of_tp": round(float(np.mean(ious)), 4) if ious else None,
                "mean_top_conf": round(float(np.mean(confs)), 4) if confs else None}
    ms_all = [r["inference_ms"] for r in rows]
    summary = {
        "weights": str(DEFAULT_WEIGHTS), "device": device, "conf_threshold": 0.25, "iou_match": 0.5,
        "images": len(rows),
        "groups": {k: stats(v) for k, v in sorted(groups.items())},
        "inference_ms": {"mean": round(float(np.mean(ms_all)), 2), "median": round(float(np.median(ms_all)), 2),
                         "max": round(float(np.max(ms_all)), 2)},
        "codex_previous_results_reused_check": {
            "compared": len(prev_match), "identical_boxes": int(sum(prev_match))},
        "caveats": [
            "TRAINED 그룹 수치는 학습 데이터 재현 결과이며 성능 지표가 아님",
            "SAME_PARCEL_HOLD 는 학습 택배와 동일 실물이라 독립 시험 아님",
            "INDEPENDENT 는 2개 실물 상자(box_002, box_003), 동일 촬영 환경. 정답 박스는 사람 확정이 아닌 assistant 검토본 → 정식 독립 평가 아님(참고용)",
            "정상/불량 판별은 미학습 → condition=UNVERIFIED",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
