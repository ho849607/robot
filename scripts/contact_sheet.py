"""processed 이미지 접촉 시트(contact sheet) 생성 — 사람이 빠르게 육안 검토하기 위한 도구.

python scripts/contact_sheet.py [--status all|ok|near_duplicate|low_quality] [--labels]
결과: results/contact_sheets/*.jpg
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from common import ANNOTATIONS_CSV, MANIFEST_CSV, PROC_IMG_DIR, RESULTS_DIR, read_csv, yolo_line_to_xyxy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", default="all")
    ap.add_argument("--labels", action="store_true", help="자동/수정 라벨 박스 표시")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--tile", type=int, default=260)
    ap.add_argument("--per-sheet", type=int, default=48)
    a = ap.parse_args()
    rows = read_csv(MANIFEST_CSV)
    if a.status != "all":
        rows = [r for r in rows if r["status"] == a.status]
    ann = {r["uid"]: r for r in read_csv(ANNOTATIONS_CSV)}
    out = RESULTS_DIR / "contact_sheets"
    out.mkdir(parents=True, exist_ok=True)
    T = a.tile
    for s in range(0, len(rows), a.per_sheet):
        chunk = rows[s:s + a.per_sheet]
        nrow = math.ceil(len(chunk) / a.cols)
        sheet = np.full((nrow * (T + 40), a.cols * T, 3), 255, np.uint8)
        for k, r in enumerate(chunk):
            p = PROC_IMG_DIR / f"{r['uid']}.jpg"
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            if a.labels and r["uid"] in ann and ann[r["uid"]].get("yolo"):
                for line in ann[r["uid"]]["yolo"].split("|"):
                    _, b = yolo_line_to_xyxy(line, w, h)
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), max(3, w // 200))
            sc = T / max(h, w)
            img = cv2.resize(img, (int(w * sc), int(h * sc)))
            y0, x0 = (k // a.cols) * (T + 40), (k % a.cols) * T
            sheet[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
            color = {"ok": (0, 140, 0), "near_duplicate": (0, 120, 255), "low_quality": (0, 0, 255)}.get(r["status"], (0, 0, 0))
            cv2.putText(sheet, r["file_name"][:18], (x0 + 3, y0 + T + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            tag = r["status"] + (f" {ann[r['uid']]['label_status']}" if r["uid"] in ann else "")
            cv2.putText(sheet, tag[:30], (x0 + 3, y0 + T + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        f = out / f"sheet_{a.status}_{s // a.per_sheet + 1:02d}{'_labels' if a.labels else ''}.jpg"
        cv2.imwrite(str(f), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f)


if __name__ == "__main__":
    main()
