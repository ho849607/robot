"""YOLO Bounding Box 자동 라벨링 (택배 전체 1개 박스).

방법 (--method)
  model : 이미 학습된 ParcelVision 모델(models/*.pt)로 택배 위치 예측 (데이터가 늘어날수록 정확)
  cv    : 배경 색상 모델 + GrabCut 기반 전경 분할 → 가장 큰 객체의 외접 사각형
  coco  : YOLO11n(COCO 사전학습) 의 유사 클래스(suitcase/handbag/backpack/book 등) 검출 — 참고용
  auto  : model 이 있으면 model, 없으면 cv. cv 결과를 coco 결과와 비교해 일치도를 기록

클래스는 폴더명(raw_data/<클래스>)에서 가져오며, 사람이 검토(review_tool.py)하기 전까지 label_status=auto 이다.
split_dataset.py 는 기본적으로 label_status=verified 인 이미지만 사용한다.

결과: processed/annotations.csv  (yolo 열: "cls cx cy w h" 여러 줄은 | 로 구분)
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import (ANNOTATIONS_CSV, CLASS_NAMES, CLASS_TO_ID, MANIFEST_CSV, MODELS_DIR, PROC_IMG_DIR,
                    REVIEW_FOLDER, read_csv, write_csv, xyxy_to_yolo)

ANN_COLS = ["uid", "file_name", "class_name", "class_id", "yolo", "label_source", "auto_score",
            "auto_flags", "coco_iou", "label_status", "class_confirmed", "composite_damage",
            "damage_types", "review_reason", "notes", "updated_at"]

COCO_PARCELISH = {"suitcase", "handbag", "backpack", "book", "laptop", "bed", "couch", "pillow"}


# ------------------------------------------------------------------ CV method

def cv_bbox(img: np.ndarray):
    """배경(테두리 대 내부 비율 + 색도 가중치) 모델과 GrabCut 으로 택배 전체 전경을 분할."""
    H, W = img.shape[:2]
    s = 640 / max(H, W)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    # 조명/반사(L) 변화나 흰색 운송장에 덜 민감하도록 색도(a, b)에 더 큰 가중치 부여
    feat = np.stack([lab[:, :, 0] * 0.35, lab[:, :, 1] * 1.6, lab[:, :, 2] * 1.6], axis=2)

    b = max(6, int(min(h, w) * 0.04))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b, :] = border_mask[-b:, :] = border_mask[:, :b] = border_mask[:, -b:] = True
    inner_mask = np.zeros((h, w), dtype=bool)
    inner_mask[int(h * 0.20):int(h * 0.80), int(w * 0.20):int(w * 0.80)] = True

    samples = np.concatenate([feat[border_mask], feat[inner_mask][::4]], axis=0)
    K = 5
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, _, centers = cv2.kmeans(samples, K, None, crit, 3, cv2.KMEANS_PP_CENTERS)

    d_all = np.linalg.norm(feat[:, :, None, :] - centers[None, None, :, :], axis=3)
    nearest = np.argmin(d_all, axis=2)
    b_freq = np.bincount(nearest[border_mask], minlength=K) / max(1, border_mask.sum())
    i_freq = np.bincount(nearest[inner_mask], minlength=K) / max(1, inner_mask.sum())

    # 테두리 비율이 내부보다 뚜렷이 높은 클러스터를 배경으로 선택 (택배가 3면 테두리에 닿는 근접 촬영 대응)
    bg_keep = (b_freq >= 0.03) & (b_freq > i_freq * 1.25)
    if not bg_keep.any():
        bg_keep = b_freq == b_freq.max()
    bg_centers = centers[bg_keep]

    d = np.min(np.linalg.norm(feat[:, :, None, :] - bg_centers[None, None], axis=3), axis=2)
    d8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, fg = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))

    # 가장 큰 연결 성분의 내부 구멍(운송장/테이프 등)을 채움
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0.0, ["no_foreground"]
    biggest = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, [biggest], -1, 255, thickness=cv2.FILLED)

    # GrabCut 정제 (배경 확실 영역과 전경 중심부 시드 지정)
    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    mask[d8 < np.percentile(d8, 25)] = cv2.GC_BGD
    mask[filled > 0] = cv2.GC_PR_FGD
    core = cv2.erode(filled, np.ones((21, 21), np.uint8))
    if core.any():
        mask[core > 0] = cv2.GC_FGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        fg2 = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg2 = filled

    fg2 = cv2.morphologyEx(fg2, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts2, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts2:
        cnts2 = [biggest]
    main_cnt = max(cnts2, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(main_cnt)
    area = cv2.contourArea(main_cnt)

    flags = []
    area_ratio = bw * bh / (w * h)
    fill = area / max(1, bw * bh)
    if area_ratio < 0.05:
        flags.append("tiny_box")
    if area_ratio > 0.97:
        flags.append("full_frame_box")
    edges_touched = sum([x <= 2, y <= 2, x + bw >= w - 2, y + bh >= h - 2])
    if edges_touched >= 3:
        flags.append(f"touches_{edges_touched}_edges")
    if fill < 0.45:
        flags.append("low_fill")
    score = round(float(np.clip(fill, 0, 1) * (0.75 if flags else 1.0)), 3)
    box = [x / s, y / s, (x + bw) / s, (y + bh) / s]
    return box, score, flags


# ------------------------------------------------------------------ model / coco

def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def yolo_best_box(model, img, allowed_names=None, conf=0.1):
    r = model.predict(img, conf=conf, verbose=False)[0]
    best = None
    for b in r.boxes:
        name = r.names[int(b.cls)]
        if allowed_names and name not in allowed_names:
            continue
        c = float(b.conf)
        if best is None or c > best[1]:
            best = (b.xyxy[0].tolist(), c, name)
    return best


def find_parcel_model():
    for p in [MODELS_DIR / "parcel_detector_best.pt", MODELS_DIR / "parcelvision_v1_best.pt"]:
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["auto", "cv", "coco", "model"], default="auto")
    ap.add_argument("--model", type=Path, default=None, help="--method model 에서 사용할 가중치")
    ap.add_argument("--overwrite", action="store_true", help="사람이 검토한(verified/review/rejected) 라벨도 덮어씀")
    ap.add_argument("--no-coco-check", action="store_true", help="YOLO11n COCO 교차 확인 생략")
    a = ap.parse_args()

    manifest = [r for r in read_csv(MANIFEST_CSV) if r["status"] == "ok"]
    old = {r["uid"]: r for r in read_csv(ANNOTATIONS_CSV)}
    method = a.method
    parcel_model = None
    if method in ("auto", "model"):
        mp = a.model or find_parcel_model()
        if mp:
            from ultralytics import YOLO
            parcel_model = YOLO(str(mp))
            method = "model"
            print(f"택배 모델 사용: {mp}")
        elif method == "model":
            raise SystemExit("학습된 택배 모델이 없습니다. --method cv 사용")
        else:
            method = "cv"
    coco = None
    if method == "coco" or not a.no_coco_check:
        from ultralytics import YOLO
        coco = YOLO(str(MODELS_DIR / "yolo11n.pt"))
    print(f"자동 라벨링 방법: {method}  (대상 {len(manifest)}장)")

    out, n_new = [], 0
    for r in manifest:
        uid = r["uid"]
        prev = old.get(uid)
        if prev and prev.get("label_status") in ("verified", "review", "rejected") and not a.overwrite:
            out.append(prev)
            continue
        img = cv2.imread(str(PROC_IMG_DIR / f"{uid}.jpg"))
        H, W = img.shape[:2]
        cls = r["folder_class"]
        row = {k: "" for k in ANN_COLS}
        row.update(uid=uid, file_name=r["file_name"], label_status="auto", class_confirmed=0,
                   composite_damage=0, updated_at=datetime.now().isoformat(timespec="seconds"))
        if cls == REVIEW_FOLDER:
            row.update(class_name="", class_id="", label_status="review", review_reason="class_unclear(folder=review)")
        else:
            row.update(class_name=cls, class_id=CLASS_TO_ID[cls])
        if r.get("source_label_status") == "provisional":
            row["notes"] = "source_manifest: class provisional — 파손 여부 사용자 확인 필요"

        box, score, flags = None, 0.0, []
        if method == "model":
            best = yolo_best_box(parcel_model, img, conf=0.05)
            if best:
                box, score = best[0], round(best[1], 3)
            else:
                flags = ["model_no_detection"]
            row["label_source"] = "auto_model"
        elif method == "cv":
            box, score, flags = cv_bbox(img)
            row["label_source"] = "auto_cv"
        coco_best = None
        if coco is not None:
            coco_best = yolo_best_box(coco, img, COCO_PARCELISH, conf=0.1)
            if method == "coco":
                if coco_best:
                    box, score = coco_best[0], round(coco_best[1], 3)
                else:
                    flags = ["coco_no_detection"]
                row["label_source"] = "auto_coco"
            elif coco_best and box is not None:
                row["coco_iou"] = round(_iou(box, coco_best[0]), 3)
        if box is None:
            row.update(yolo="", label_status="review", review_reason=";".join(flags) or "no_box")
        else:
            cx, cy, bw, bh = xyxy_to_yolo(box, W, H)
            cid = row["class_id"] if row["class_id"] != "" else 0
            row["yolo"] = f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        row["auto_score"], row["auto_flags"] = score, ";".join(flags)
        out.append(row)
        n_new += 1
    write_csv(ANNOTATIONS_CSV, out, ANN_COLS)
    st = {}
    for r in out:
        st[r["label_status"]] = st.get(r["label_status"], 0) + 1
    print(f"신규/갱신 {n_new}장, 라벨 상태: {st}")
    flagged = [r for r in out if r.get("auto_flags")]
    for r in flagged:
        print(f"  [확인 필요] {r['file_name']}: {r['auto_flags']}")
    print(f"저장: {ANNOTATIONS_CSV}")
    print("다음: python scripts/review_tool.py  (GUI 검토)  또는  python scripts/contact_sheet.py --status ok --labels")


if __name__ == "__main__":
    main()
