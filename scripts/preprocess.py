"""ParcelVision 전처리.

처리 내용
  1. raw_data/<클래스>/**  의 HEIC/JPG/JPEG/PNG 스캔 (raw_data/review = 판정 불명확 이미지, 학습 제외)
  2. 손상 이미지 검출(로드 실패), EXIF 회전 보정, HEIC → JPG 변환, 최대 변 1920px 리사이즈
  3. SHA-256 완전 중복 검출 (파일 바이트 + 디코딩 픽셀)
  4. 품질 검사: 흐림(Laplacian 분산), 노출(평균 밝기), 해상도
  5. Perceptual Hash(pHash) 유사 이미지 검출 → 유사 그룹 내 가장 선명한 1장만 유지(기본)
  6. 택배 ID(parcel_id) 결정: 하위 폴더 > raw_data/source_manifest.csv > 촬영 시각 근접(연사) 추론
     + pHash 유사 그룹은 같은 택배로 강제 병합 (학습/검증 누수 방지)
  7. processed/pii_masks.json 의 운송장 마스킹 재적용
  8. processed/manifest.csv, reports/preprocess_report.{md,json} 생성

원본(raw_data)은 읽기만 하며 절대 수정/삭제하지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from common import (CLASS_NAMES, MANIFEST_CSV, PII_MASKS_JSON, PROC_IMG_DIR, PROCESSED_MAX_SIDE, RAW_DIR,
                    REPORTS_DIR, REVIEW_FOLDER, ROOT, IMAGE_EXTS, exif_datetime, load_image, pil_to_bgr,
                    read_csv, read_json, sha256_file, write_csv, write_json)

SOURCE_MANIFEST = RAW_DIR / "source_manifest.csv"


def resize_max(img: Image.Image, max_side: int = PROCESSED_MAX_SIDE) -> Image.Image:
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return img


def quality_metrics(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 1024 / max(gray.shape)
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # 중앙 영역 선명도(배경이 흐린 아웃포커스 사진 보정용)
    h, w = gray.shape
    c = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    lap_c = float(cv2.Laplacian(c, cv2.CV_64F).var())
    return {"blur_score": round(lap, 1), "blur_score_center": round(lap_c, 1),
            "brightness": round(float(gray.mean()), 1), "contrast": round(float(gray.std()), 1)}


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_")


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def load_source_manifest():
    m = {}
    for r in read_csv(SOURCE_MANIFEST):
        r = {k.lstrip("\ufeff"): v for k, v in r.items()}
        if r.get("status") != "keep":
            continue
        m[Path(r["archive_path"]).name] = r
    return m


def scan(args):
    src_meta = load_source_manifest()
    files = []
    for cls_dir in sorted(RAW_DIR.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name == "videos":
            continue
        if cls_dir.name not in CLASS_NAMES and cls_dir.name != REVIEW_FOLDER:
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."):
                files.append((cls_dir.name, p))

    PROC_IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows, seen_file, seen_pix = [], {}, {}
    for cls, p in files:
        rel = p.relative_to(ROOT).as_posix()
        sub = p.relative_to(RAW_DIR / cls).parts
        r = {"src_path": rel, "folder_class": cls, "file_name": p.name, "ext": p.suffix.lower(),
             "status": "ok", "reasons": "", "needs_review": 0}
        r["sha256"] = sha256_file(p)
        r["uid"] = f"{cls}__{_safe(p.stem)}__{r['sha256'][:8]}"
        meta = src_meta.get(p.name, {})
        r["view"] = meta.get("view", "")
        r["source_label_status"] = meta.get("label_status", "")
        # 택배 ID 결정
        if len(sub) >= 2:
            r["parcel_id"], r["parcel_id_source"] = f"{cls}/{sub[0]}", "folder"
        elif meta.get("parcel_id"):
            r["parcel_id"], r["parcel_id_source"] = meta["parcel_id"], "source_manifest"
        else:
            r["parcel_id"], r["parcel_id_source"] = "", ""
        r["capture_time"] = exif_datetime(p) or ""

        if r["sha256"] in seen_file:
            r.update(status="exact_duplicate", reasons="sha256_file", dup_of=seen_file[r["sha256"]])
            rows.append(r)
            continue
        seen_file[r["sha256"]] = r["uid"]
        try:
            img = load_image(p)
        except Exception as e:
            r.update(status="corrupt", reasons=f"load_error:{e.__class__.__name__}")
            rows.append(r)
            continue
        r["orig_w"], r["orig_h"] = img.size
        img = resize_max(img)
        arr = np.asarray(img)
        pix = hashlib.sha256(arr.tobytes()).hexdigest()
        if pix in seen_pix:
            r.update(status="exact_duplicate", reasons="sha256_pixels", dup_of=seen_pix[pix])
            rows.append(r)
            continue
        seen_pix[pix] = r["uid"]
        r["w"], r["h"] = img.size
        r["phash"] = str(imagehash.phash(img, hash_size=8))
        r["dhash"] = str(imagehash.dhash(img, hash_size=8))
        bgr = pil_to_bgr(img)
        r.update(quality_metrics(bgr))
        reasons = []
        if min(r["orig_w"], r["orig_h"]) < args.min_side:
            reasons.append("too_small")
        if r["blur_score"] < args.blur_threshold and r["blur_score_center"] < args.blur_threshold:
            reasons.append("blurry")
        if r["brightness"] < args.dark_threshold:
            reasons.append("too_dark")
        if r["brightness"] > args.bright_threshold:
            reasons.append("overexposed")
        if r["contrast"] < args.contrast_threshold:
            reasons.append("low_contrast")
        if reasons:
            r.update(status="low_quality", reasons=";".join(reasons))
        if cls == REVIEW_FOLDER:
            r["needs_review"] = 1
            r["reasons"] = (r["reasons"] + ";" if r["reasons"] else "") + "class_unclear"
        cv2.imwrite(str(PROC_IMG_DIR / f"{r['uid']}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(r)
    return rows


def near_duplicates(rows, threshold: int, drop: bool):
    """pHash 해밍거리 ≤ threshold 인 이미지를 한 그룹으로 묶고, 그룹 내 가장 선명한 1장만 유지."""
    cand = [r for r in rows if r["status"] in ("ok", "low_quality")]
    hashes = [imagehash.hex_to_hash(r["phash"]) for r in cand]
    uf = UF()
    dists = []
    for i in range(len(cand)):
        uf.find(i)
        for j in range(i + 1, len(cand)):
            d = hashes[i] - hashes[j]
            dists.append(d)
            if d <= threshold:
                uf.union(i, j)
    groups = defaultdict(list)
    for i in range(len(cand)):
        groups[uf.find(i)].append(i)
    gid = 0
    for members in groups.values():
        gid += 1
        name = f"ndg_{gid:04d}"
        for i in members:
            cand[i]["near_dup_group"] = name
            cand[i]["near_dup_group_size"] = len(members)
        if len(members) > 1 and drop:
            ok_members = [i for i in members if cand[i]["status"] == "ok"] or members
            keeper = max(ok_members, key=lambda i: cand[i]["blur_score"])
            for i in members:
                if i != keeper and cand[i]["status"] == "ok":
                    cand[i]["status"] = "near_duplicate"
                    cand[i]["reasons"] = f"phash<= {threshold}"
                    cand[i]["dup_of"] = cand[keeper]["uid"]
    return dists


def assign_parcels(rows, burst_gap_sec: int):
    """택배 ID 가 없는 이미지는 같은 폴더 내 촬영 시각 간격 ≤ burst_gap_sec 이면 같은 연사 그룹으로 추론.
    또한 pHash 유사 그룹은 무조건 같은 택배 그룹으로 병합한다."""
    by_cls = defaultdict(list)
    for r in rows:
        if r["status"] in ("corrupt",):
            continue
        if not r["parcel_id"]:
            by_cls[r["folder_class"]].append(r)
    for cls, rs in by_cls.items():
        timed = [r for r in rs if r["capture_time"]]
        untimed = [r for r in rs if not r["capture_time"]]
        timed.sort(key=lambda r: r["capture_time"])
        n, prev = 0, None
        for r in timed:
            t = datetime.strptime(r["capture_time"][:19], "%Y:%m:%d %H:%M:%S")
            if prev is None or (t - prev).total_seconds() > burst_gap_sec:
                n += 1
            prev = t
            r["parcel_id"], r["parcel_id_source"] = f"{cls}/burst_{n:03d}", "inferred_capture_time"
        for r in untimed:
            r["parcel_id"], r["parcel_id_source"] = f"{cls}/single_{r['uid'][-8:]}", "inferred_single(no_exif)"
    # 유사 그룹 병합
    uf = UF()
    for r in rows:
        if r.get("parcel_id"):
            uf.find(r["parcel_id"])
            if r.get("near_dup_group"):
                uf.union(r["parcel_id"], "ND::" + r["near_dup_group"])
    for r in rows:
        if r.get("parcel_id"):
            root = uf.find(r["parcel_id"])
            if root.startswith("ND::"):  # 그룹 대표가 ND 노드인 경우, 구성원 중 실제 ID로 대체
                members = sorted({x["parcel_id"] for x in rows if x.get("parcel_id") and uf.find(x["parcel_id"]) == root})
                root = members[0]
            r["split_group"] = root


def write_report(rows, dists, args):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stat = Counter(r["status"] for r in rows)
    per_cls = defaultdict(Counter)
    parcels = defaultdict(set)
    for r in rows:
        per_cls[r["folder_class"]][r["status"]] += 1
        if r["status"] == "ok":
            parcels[r["folder_class"]].add(r.get("split_group", r["parcel_id"]))
    ok = [r for r in rows if r["status"] == "ok"]
    allq = [r for r in rows if "blur_score" in r]
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": vars(args),
        "total_files": len(rows),
        "status_counts": dict(stat),
        "per_class": {c: dict(per_cls.get(c, {})) for c in CLASS_NAMES + [REVIEW_FOLDER]},
        "usable_images_per_class": {c: per_cls.get(c, Counter())["ok"] for c in CLASS_NAMES},
        "independent_parcels_per_class": {c: len(parcels.get(c, set())) for c in CLASS_NAMES},
        "parcel_id_sources": dict(Counter(r.get("parcel_id_source", "") for r in rows if r["status"] == "ok")),
        "views": dict(Counter(r.get("view", "") for r in ok)),
        "blur_score_stats": _stats([r["blur_score"] for r in allq]),
        "brightness_stats": _stats([r["brightness"] for r in allq]),
        "phash_pair_distance_hist": {int(k): v for k, v in sorted(Counter(dists).items())} if dists else {},
        "near_dup_groups": len({r["near_dup_group"] for r in rows if r.get("near_dup_group")}),
        "missing_classes": [c for c in CLASS_NAMES if per_cls.get(c, Counter())["ok"] == 0],
    }
    write_json(REPORTS_DIR / "preprocess_report.json", summary)
    L = ["# 전처리 보고서", "", f"- 생성 시각: {summary['generated_at']}", f"- 처리 파일: {len(rows)}장", "",
         "## 상태별 수량", "", "| 상태 | 수량 |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in stat.most_common()]
    L += ["", "## 클래스별 수량", "", "| 클래스 | 사용 가능(ok) | 유사중복 제외 | 품질불량 | 손상 | 완전중복 | 독립 택배 수 |", "|---|---|---|---|---|---|---|"]
    for c in CLASS_NAMES + [REVIEW_FOLDER]:
        pc = per_cls.get(c, Counter())
        L.append(f"| {c} | {pc['ok']} | {pc['near_duplicate']} | {pc['low_quality']} | {pc['corrupt']} | {pc['exact_duplicate']} | {len(parcels.get(c, set()))} |")
    L += ["", f"- 데이터 없는 클래스: {', '.join(summary['missing_classes']) or '없음'}",
          f"- 택배 ID 출처: {summary['parcel_id_sources']}",
          f"- 촬영 뷰 분포(ok): {summary['views']}",
          f"- 흐림 점수(Laplacian var) 통계: {summary['blur_score_stats']} (임계값 {args.blur_threshold})",
          f"- 밝기 통계: {summary['brightness_stats']}",
          f"- pHash 유사 임계값: 해밍거리 ≤ {args.phash_threshold}, 유사 그룹 수 {summary['near_dup_groups']}",
          "", "## 제외/검토 이미지", "", "| 파일 | 상태 | 사유 | 대표(dup_of) | blur |", "|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "ok" or r.get("needs_review"):
            L.append(f"| {r['file_name']} | {r['status']} | {r['reasons']} | {r.get('dup_of', '')} | {r.get('blur_score', '')} |")
    (REPORTS_DIR / "preprocess_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return summary


def _stats(v):
    if not v:
        return {}
    a = np.array(v, dtype=float)
    return {"min": round(a.min(), 1), "p10": round(np.percentile(a, 10), 1), "median": round(np.median(a), 1), "max": round(a.max(), 1)}


def reapply_masks(rows):
    from mask_pii import apply_masks

    masks = read_json(PII_MASKS_JSON, default={})
    for r in rows:
        e = masks.get(r["uid"])
        r["pii_mask"] = ""
        if e and e.get("rects"):
            p = PROC_IMG_DIR / f"{r['uid']}.jpg"
            if p.exists():
                cv2.imwrite(str(p), apply_masks(cv2.imread(str(p)), e["rects"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
                r["pii_mask"] = e.get("status", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phash-threshold", type=int, default=4, help="pHash 해밍거리 이하를 유사 이미지로 판단")
    ap.add_argument("--keep-near-dups", action="store_true", help="유사 이미지를 제거하지 않고 그룹만 기록")
    ap.add_argument("--blur-threshold", type=float, default=30.0)
    ap.add_argument("--dark-threshold", type=float, default=35.0)
    ap.add_argument("--bright-threshold", type=float, default=235.0)
    ap.add_argument("--contrast-threshold", type=float, default=12.0)
    ap.add_argument("--min-side", type=int, default=480)
    ap.add_argument("--burst-gap-sec", type=int, default=90)
    args = ap.parse_args()

    rows = scan(args)
    dists = near_duplicates(rows, args.phash_threshold, drop=not args.keep_near_dups)
    assign_parcels(rows, args.burst_gap_sec)
    reapply_masks(rows)
    # 더 이상 manifest 에 없는 이전 산출물 정리 (processed/ 는 전처리가 생성한 파생 파일만 존재)
    keep = {f"{r['uid']}.jpg" for r in rows}
    for f in PROC_IMG_DIR.glob("*.jpg"):
        if f.name not in keep:
            f.unlink()
    cols = ["uid", "src_path", "file_name", "folder_class", "status", "reasons", "needs_review", "dup_of",
            "parcel_id", "parcel_id_source", "split_group", "view", "source_label_status", "capture_time",
            "near_dup_group", "near_dup_group_size", "orig_w", "orig_h", "w", "h", "blur_score",
            "blur_score_center", "brightness", "contrast", "phash", "dhash", "sha256", "ext", "pii_mask"]
    write_csv(MANIFEST_CSV, rows, cols)
    s = write_report(rows, dists, args)
    print(f"manifest: {MANIFEST_CSV}")
    print("상태:", s["status_counts"])
    print("클래스별 사용 가능:", s["usable_images_per_class"])
    print("독립 택배 수:", s["independent_parcels_per_class"])
    print("pHash 거리 분포:", s["phash_pair_distance_hist"] if len(s["phash_pair_distance_hist"]) < 40 else "...")
    print(f"보고서: {REPORTS_DIR / 'preprocess_report.md'}")


if __name__ == "__main__":
    main()
