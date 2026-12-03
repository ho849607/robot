"""운송장 개인정보(PII) 마스킹 도구.

- 원본(raw_data)은 절대 수정하지 않는다. 마스킹은 processed/images 에만 적용된다.
- 마스킹 영역은 processed/pii_masks.json 에 저장되어, preprocess.py 를 다시 실행해도 자동 재적용된다.
- 자동 탐지: QR코드 / 바코드 / 흰색 사각 라벨(텍스트 밀도 높음) 후보를 찾는다.
  자동 탐지는 완벽하지 않으므로 반드시 사람이 확인해야 한다 (status=auto → 검토 필요).
- 마스킹 방식: 강한 픽셀화(pixelate) + 블러. 검은 박스보다 모델이 인위적 특징을 학습할 위험이 적다.

사용법:
  python scripts/mask_pii.py --auto            # 전체 이미지 자동 탐지 후 후보 저장/적용 (검토 필요 표시)
  python scripts/mask_pii.py --interactive     # 이미지별 확인/추가/삭제 (OpenCV 창)
  python scripts/mask_pii.py --preview         # 마스킹 결과 미리보기 시트를 results/pii_preview 에 저장

인터랙티브 키:
  y: 현재 후보 확정   a: 사각형 직접 추가(드래그 후 Enter)   d: 이 이미지 마스크 전부 삭제
  n: 다음   p: 이전   q: 저장 후 종료
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from common import MANIFEST_CSV, PII_MASKS_JSON, PROC_IMG_DIR, RESULTS_DIR, read_csv, read_json, write_json


# ---------------------------------------------------------------- masking

def apply_masks(img: np.ndarray, rects: List[List[int]], block: int = 18) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for r in rects:
        x1, y1, x2, y2 = [int(v) for v in r]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        small = cv2.resize(roi, (max(1, rw // block), max(1, rh // block)), interpolation=cv2.INTER_LINEAR)
        pix = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (0, 0), 3)
    return out


# ---------------------------------------------------------------- detection

def _expand(r, w, h, ratio=0.06):
    x1, y1, x2, y2 = r
    dx, dy = (x2 - x1) * ratio, (y2 - y1) * ratio
    return [int(max(0, x1 - dx)), int(max(0, y1 - dy)), int(min(w, x2 + dx)), int(min(h, y2 + dy))]


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detect_candidates(img: np.ndarray) -> List[dict]:
    h, w = img.shape[:2]
    cands = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1) QR 코드
    try:
        ok, pts = cv2.QRCodeDetector().detectMulti(gray)
        if ok and pts is not None:
            for p in pts:
                x, y, bw, bh = cv2.boundingRect(p.astype(np.int32))
                cands.append({"rect": _expand([x, y, x + bw, y + bh], w, h, 0.3), "type": "qr"})
    except Exception:
        pass
    # 2) 바코드
    try:
        bd = cv2.barcode.BarcodeDetector()
        res = bd.detectAndDecode(gray)
        pts = res[-1] if isinstance(res, tuple) else None
        if pts is not None and len(pts):
            for p in np.asarray(pts):
                x, y, bw, bh = cv2.boundingRect(np.asarray(p).astype(np.int32))
                if bw * bh > 0:
                    cands.append({"rect": _expand([x, y, x + bw, y + bh], w, h, 0.3), "type": "barcode"})
    except Exception:
        pass
    # 3) 흰색(저채도·고명도) 직사각형 + 텍스트 밀도 높은 라벨 후보
    #    은색/회색 비닐 자체가 밝게 반사되므로 여러 명도 임계값을 시도한다.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 80, 200)
    k = max(9, int(min(w, h) * 0.02)) | 1
    labels_found = []
    for v_lo in (215, 200, 185, 170):
        white = cv2.inRange(hsv, (0, 0, v_lo), (180, 70, 255))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if not (0.01 * w * h <= area <= 0.30 * w * h):
                continue
            rect = cv2.minAreaRect(c)
            rw, rh = rect[1]
            if rw * rh == 0 or area / (rw * rh) < 0.65:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                continue  # 화면 가장자리에 걸친 큰 반사면/배경 제외
            density = edges[y:y + bh, x:x + bw].mean() / 255.0
            if density < 0.05:  # 글자/바코드가 거의 없는 흰 면(반사광)은 제외
                continue
            box = [x, y, x + bw, y + bh]
            if any(_iou(box, b["rect"]) > 0.3 for b in labels_found):
                continue
            labels_found.append({"rect": box, "type": "label", "text_density": round(density, 3), "v_lo": v_lo})
    for l in labels_found:
        l["rect"] = _expand(l["rect"], w, h)
        cands.append(l)

    # 바코드/QR 를 포함하는 라벨이 있으면 라벨 사각형으로 통합
    labels = [c for c in cands if c["type"] == "label"]
    merged = []
    for c in cands:
        if c["type"] in ("qr", "barcode"):
            x1, y1, x2, y2 = c["rect"]
            inside = any(l["rect"][0] <= x1 and l["rect"][1] <= y1 and l["rect"][2] >= x2 and l["rect"][3] >= y2 for l in labels)
            if inside:
                continue
        merged.append(c)
    return merged


# ---------------------------------------------------------------- CLI

def _load_masks():
    return read_json(PII_MASKS_JSON, default={})


def _ok_rows():
    return [r for r in read_csv(MANIFEST_CSV) if r.get("status") == "ok"]


def _unmasked_image(uid: str):
    """processed 이미지는 이미 마스크가 적용되어 있을 수 있으므로 원본에서 다시 생성."""
    from common import ROOT, load_image, pil_to_bgr
    from preprocess import resize_max

    row = next((r for r in read_csv(MANIFEST_CSV) if r["uid"] == uid), None)
    if row is None:
        return None
    img = pil_to_bgr(resize_max(load_image(ROOT / row["src_path"])))
    return img


def run_auto(overwrite: bool):
    masks = _load_masks()
    rows = _ok_rows()
    n_found = 0
    for r in rows:
        uid = r["uid"]
        if uid in masks and masks[uid].get("status") == "verified" and not overwrite:
            continue
        img = _unmasked_image(uid)
        if img is None:
            continue
        cands = detect_candidates(img)
        masks[uid] = {"status": "auto", "rects": [c["rect"] for c in cands], "types": [c["type"] for c in cands]}
        if cands:
            n_found += 1
            cv2.imwrite(str(PROC_IMG_DIR / f"{uid}.jpg"), apply_masks(img, masks[uid]["rects"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    write_json(PII_MASKS_JSON, masks)
    print(f"자동 탐지 완료: {len(rows)}장 중 {n_found}장에서 운송장 후보 발견 -> {PII_MASKS_JSON}")
    print("※ 자동 탐지는 누락/오탐 가능. --interactive 또는 --preview 로 반드시 확인하세요.")


def run_interactive():
    masks = _load_masks()
    rows = _ok_rows()
    if not rows:
        print("처리할 이미지 없음. 먼저 preprocess.py 실행")
        return
    i = 0
    win = "PII mask  [y]confirm [a]add [d]clear [n]next [p]prev [q]quit"
    while 0 <= i < len(rows):
        uid = rows[i]["uid"]
        img = _unmasked_image(uid)
        entry = masks.get(uid) or {"status": "auto", "rects": [c["rect"] for c in detect_candidates(img)]}
        scale = min(1.0, 1200 / max(img.shape[:2]))
        while True:
            vis = apply_masks(img, entry["rects"])
            for r in entry["rects"]:
                cv2.rectangle(vis, (r[0], r[1]), (r[2], r[3]), (0, 165, 255), 3)
            cv2.putText(vis, f"{i + 1}/{len(rows)} {uid} [{entry['status']}]", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            disp = cv2.resize(vis, None, fx=scale, fy=scale)
            cv2.imshow(win, disp)
            k = cv2.waitKey(0) & 0xFF
            if k == ord("a"):
                r = cv2.selectROI(win, cv2.resize(img, None, fx=scale, fy=scale), showCrosshair=True)
                if r[2] > 0 and r[3] > 0:
                    x, y, bw, bh = [int(v / scale) for v in r]
                    entry["rects"].append([x, y, x + bw, y + bh])
            elif k == ord("d"):
                entry["rects"] = []
            elif k in (ord("y"), ord("n"), ord("p"), ord("q")):
                if k == ord("y"):
                    entry["status"] = "verified"
                masks[uid] = entry
                cv2.imwrite(str(PROC_IMG_DIR / f"{uid}.jpg"), apply_masks(img, entry["rects"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
                write_json(PII_MASKS_JSON, masks)
                if k == ord("q"):
                    cv2.destroyAllWindows()
                    return
                i += -1 if k == ord("p") else 1
                break
    cv2.destroyAllWindows()


def run_preview():
    masks = _load_masks()
    out = RESULTS_DIR / "pii_preview"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for uid, e in masks.items():
        p = PROC_IMG_DIR / f"{uid}.jpg"
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        for r in e.get("rects", []):
            cv2.rectangle(img, (r[0], r[1]), (r[2], r[3]), (0, 165, 255), 3)
        cv2.putText(img, f"{e.get('status')} masks={len(e.get('rects', []))}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        s = 800 / max(img.shape[:2])
        cv2.imwrite(str(out / f"{uid}.jpg"), cv2.resize(img, None, fx=s, fy=s))
        n += 1
    print(f"{n}장 미리보기 저장: {out}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--auto", action="store_true")
    g.add_argument("--interactive", action="store_true")
    g.add_argument("--preview", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="--auto 시 사람이 확정한(verified) 마스크도 다시 탐지")
    a = ap.parse_args()
    if a.auto:
        run_auto(a.overwrite)
    elif a.interactive:
        run_interactive()
    else:
        run_preview()


if __name__ == "__main__":
    main()
