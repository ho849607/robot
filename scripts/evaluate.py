"""ParcelVision 모델 성능 평가 스크립트 (evaluate.py).

출력 지표:
  - Precision, Recall, F1-score, mAP50, mAP50-95
  - Confusion Matrix (시각화 PNG + 마크다운 표)
  - 클래스별 검출 성능
  - [핵심 안전 지표] 불량 택배를 정상으로 잘못 판단하거나 놓친 사례 (False Normal / Missed Defect)
  - 정상 택배를 불량으로 잘못 판단한 사례 (False Defect)
  - 추론 속도 (ms/image, FPS)

원칙:
  - 실제 학습된 best.pt 또는 독립 검증/테스트 이미지가 없으면 절대 임의 수치를 생성하지 않고
    미평가(NOT_EVALUATED) 상태와 사유만 기록한다.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from common import (DATA_YAML, MODELS_DIR, READINESS_JSON, REPORTS_DIR, RESULTS_DIR,
                    is_defect, is_normal, read_json, select_device, write_json, yolo_line_to_xyxy)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def write_unready_report(reason: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    obj = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "NOT_EVALUATED",
        "reason": reason,
        "metrics": None,
    }
    write_json(REPORTS_DIR / "evaluation_report.json", obj)
    md = [
        "# 모델 성능 평가 보고서",
        "",
        f"- 생성 시각: `{obj['evaluated_at']}`",
        "- 상태: **`NOT_EVALUATED` (미실행 — 가상 수치 생성 금지 원칙 준수)**",
        f"- 사유: {reason}",
        "",
        "## 실행 조건 안내",
        "1. 불량 클래스(`bag_tear`, `box_dent`, `box_tear`) 및 추가 실물 소포 이미지를 `raw_data/` 에 추가",
        "2. `preprocess.py` → `autolabel.py` → `review_tool.py` → `split_dataset.py` 실행",
        "3. `train.py` 로 `models/best.pt` 생성 후 `evaluate.py` 재실행",
    ]
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[평가 보류] {reason}")
    print(f"보고서 기록: {REPORTS_DIR / 'evaluation_report.md'}")


def audit_safety_cases(model, img_dir: Path, lbl_dir: Path, names: dict[int, str],
                       out_dir: Path, conf: float, iou_match: float = 0.5) -> dict:
    """개별 이미지 추론을 통해 (불량->정상 오분류 / 불량 미검출) 및 (정상->불량 오분류) 사례를 전수 조사."""
    fn_dir = out_dir / "false_normal_critical"
    fp_dir = out_dir / "false_defect"
    fn_dir.mkdir(parents=True, exist_ok=True)
    fp_dir.mkdir(parents=True, exist_ok=True)

    n_cls = len(names)
    # 행: 실제(GT + background), 열: 예측(pred + missed)
    cm = np.zeros((n_cls + 1, n_cls + 1), dtype=int)
    defect_to_normal = []
    normal_to_defect = []
    latencies_ms = []

    img_files = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    for img_p in img_files:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        gts = []
        if lbl_p.exists():
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    cid, box = yolo_line_to_xyxy(ln, w, h)
                    gts.append({"cid": cid, "name": names[cid], "box": box, "matched": False})

        t0 = time.perf_counter()
        res = model.predict(img, conf=conf, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = []
        for b in res.boxes:
            pcid = int(b.cls)
            preds.append({"cid": pcid, "name": names[pcid], "conf": float(b.conf), "box": b.xyxy[0].tolist(), "used": False})
        preds.sort(key=lambda x: x["conf"], reverse=True)

        for g in gts:
            best_p, best_iou = None, 0.0
            for p in preds:
                if p["used"]:
                    continue
                v = box_iou(g["box"], p["box"])
                if v > best_iou:
                    best_iou, best_p = v, p
            if best_p is not None and best_iou >= iou_match:
                best_p["used"] = True
                g["matched"] = True
                cm[g["cid"], best_p["cid"]] += 1
                if is_defect(g["name"]) and is_normal(best_p["name"]):
                    case = {"file": img_p.name, "gt": g["name"], "pred": best_p["name"],
                            "conf": round(best_p["conf"], 4), "type": "defect_misclassified_as_normal"}
                    defect_to_normal.append(case)
                    vis = img.copy()
                    x1, y1, x2, y2 = map(int, best_p["box"])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(vis, f"GT:{g['name']} -> PRED:{best_p['name']} ({best_p['conf']:.2f})",
                                (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imwrite(str(fn_dir / img_p.name), vis)
                elif is_normal(g["name"]) and is_defect(best_p["name"]):
                    case = {"file": img_p.name, "gt": g["name"], "pred": best_p["name"],
                            "conf": round(best_p["conf"], 4), "type": "normal_misclassified_as_defect"}
                    normal_to_defect.append(case)
                    vis = img.copy()
                    x1, y1, x2, y2 = map(int, best_p["box"])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 3)
                    cv2.putText(vis, f"GT:{g['name']} -> PRED:{best_p['name']} ({best_p['conf']:.2f})",
                                (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    cv2.imwrite(str(fp_dir / img_p.name), vis)
            else:
                cm[g["cid"], n_cls] += 1  # 미검출(background)
                if is_defect(g["name"]):
                    defect_to_normal.append({"file": img_p.name, "gt": g["name"], "pred": "NONE(missed)",
                                             "conf": 0.0, "type": "defect_missed"})
                    vis = img.copy()
                    x1, y1, x2, y2 = map(int, g["box"])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(vis, f"MISSED DEFECT GT:{g['name']}", (12, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imwrite(str(fn_dir / f"missed_{img_p.name}"), vis)

        for p in preds:
            if not p["used"]:
                cm[n_cls, p["cid"]] += 1

    # Confusion Matrix 시각화 저장
    labels = [names[i] for i in range(n_cls)] + ["background/missed"]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("ParcelVision Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    cm_path = out_dir / "confusion_matrix_audit.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "confusion_matrix": cm.tolist(),
        "confusion_labels": labels,
        "confusion_matrix_png": str(cm_path),
        "defect_as_normal_or_missed": defect_to_normal,
        "normal_as_defect": normal_to_defect,
        "mean_inference_ms": round(mean_ms, 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=MODELS_DIR / "best.pt")
    ap.add_argument("--data", type=Path, default=DATA_YAML)
    ap.add_argument("--split", choices=["val", "test", "auto"], default="auto")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if not args.weights.exists():
        alt = MODELS_DIR / "parcel_detector_best.pt"
        if alt.exists():
            write_unready_report(f"5클래스 불량 검출 모델({args.weights})이 아직 없으며 1단계 소포 인식 모델({alt.name})만 존재합니다.")
        else:
            write_unready_report(f"학습된 가중치 파일이 존재하지 않습니다: {args.weights}")
        return

    if not args.data.exists():
        write_unready_report(f"data.yaml 이 존재하지 않습니다: {args.data}")
        return

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    base = Path(cfg.get("path", args.data.parent))
    names = {int(k): str(v) for k, v in cfg["names"].items()}

    split = args.split
    if split == "auto":
        test_imgs = list((base / cfg.get("test", "images/test")).glob("*"))
        split = "test" if test_imgs else "val"
    img_dir = base / cfg[split]
    lbl_dir = base / "labels" / split
    imgs = [p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not imgs:
        write_unready_report(f"'{split}' 세트의 평가 이미지가 0장입니다 (동일 소포 누수 방지로 비워짐). 추가 실물 소포 데이터를 수집하세요.")
        return

    hw = select_device()
    device = args.device if args.device is not None else hw["device"]
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    from ultralytics import YOLO

    out_dir = RESULTS_DIR / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.data), split=split, device=device, project=str(RESULTS_DIR), name="val_metrics", exist_ok=True)

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    per_class = []
    for idx, cls_idx in enumerate(metrics.box.ap_class_index):
        cid = int(cls_idx)
        cp, cr, cap50, cap = metrics.box.class_result(idx)
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
        per_class.append({
            "class_id": cid,
            "class_name": names.get(cid, str(cid)),
            "precision": round(float(cp), 4),
            "recall": round(float(cr), 4),
            "f1": round(float(cf1), 4),
            "mAP50": round(float(cap50), 4),
            "mAP50_95": round(float(cap), 4),
        })

    audit = audit_safety_cases(model, img_dir, lbl_dir, names, out_dir, conf=args.conf)
    readiness = read_json(READINESS_JSON, default={})

    report = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "EVALUATED",
        "weights": str(args.weights),
        "split": split,
        "num_images": len(imgs),
        "generalization_claim_allowed": readiness.get("generalization_claim_allowed", False),
        "generalization_note": readiness.get("generalization_note", ""),
        "overall": {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1_score": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        },
        "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()},
        "audit": audit,
        "per_class": per_class,
    }
    write_json(REPORTS_DIR / "evaluation_report.json", report)

    L = [
        "# 모델 성능 평가 보고서",
        "",
        f"- 평가 시각: `{report['evaluated_at']}`",
        f"- 가중치: `{report['weights']}`",
        f"- 평가 세트: `{split}` ({len(imgs)}장)",
        f"- 일반화 성능 해석 가능 여부: **`{report['generalization_claim_allowed']}`** ({report['generalization_note']})",
        "",
        "## 전체 성능 지표",
        "",
        "| Precision | Recall | F1-score | mAP50 | mAP50-95 | 평균 추론 시간(ms) | FPS |",
        "|---|---|---|---|---|---|---|",
        f"| {p:.4f} | {r:.4f} | {f1:.4f} | {map50:.4f} | {map50_95:.4f} | {audit['mean_inference_ms']} | {audit['fps']} |",
        "",
        "## 클래스별 검출 성능",
        "",
        "| 클래스 | Precision | Recall | F1-score | AP50 | AP50-95 |",
        "|---|---|---|---|---|---|",
    ]
    for c in per_class:
        L.append(f"| `{c['class_name']}` | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['mAP50']:.4f} | {c['mAP50_95']:.4f} |")

    L += [
        "",
        "## 핵심 오분류 검토 (로봇팔 분류 안전성)",
        "",
        f"### 1) [치명적] 불량 택배를 정상으로 오분류하거나 놓친 사례: **{len(audit['defect_as_normal_or_missed'])}건**",
    ]
    for item in audit["defect_as_normal_or_missed"]:
        L.append(f"- `{item['file']}`: 실제 `{item['gt']}` → 예측 `{item['pred']}` (conf={item['conf']})")
    L.append("")
    L.append(f"### 2) 정상 택배를 불량으로 오분류한 사례: **{len(audit['normal_as_defect'])}건**")
    for item in audit["normal_as_defect"]:
        L.append(f"- `{item['file']}`: 실제 `{item['gt']}` → 예측 `{item['pred']}` (conf={item['conf']})")
    L += ["", f"- Confusion Matrix 이미지: `{audit['confusion_matrix_png']}`"]
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"평가 완료 -> {REPORTS_DIR / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
