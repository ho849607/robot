"""One-shot fresh real-image audit. Never use this report to tune the frozen model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import sys
import time

from train_supervised import digest, load_manifest, parse_label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v3" / "scripts"))
STATUSES = ("COMPLIANT", "NONCOMPLIANT", "REVIEW", "NO_BOX")

def child(root, value):
    p = (root / value).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError("Invalid input path")
    return p

def iou(a, b):
    intersection = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area = lambda q: max(0,q[2]-q[0])*max(0,q[3]-q[1])
    return intersection / max(1e-9, area(a)+area(b)-intersection)

def audit_inputs(root, manifest, old_root, old_manifest):
    old = load_manifest(old_root, old_manifest)
    old_groups = {r["group"].strip() for r in old.values() if r["group"].strip()}
    old_hashes = {digest(p) for p in old}
    seen = set()
    rows = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            p = child(root, r["image"])
            label = child(root, r["label"])
            g = r["group"].strip()
            if not g or g in old_groups:
                raise ValueError("Use a new, independently identified physical group")
            if r["source"] != "real" or r["confirmed"].lower() != "yes":
                raise ValueError("Fresh test requires human-confirmed real capture")
            h = digest(p)
            if h in old_hashes or h in seen:
                raise ValueError("Exact image duplicate or previously used image")
            seen.add(h)
            if not label.read_text(encoding="utf-8-sig").strip():
                rows.append((p,g,"NO_BOX",None))
                continue
            ann = parse_label(label)
            boxes = [a for a in ann if a[0] == 0]
            if len(boxes) != 1:
                raise ValueError("Fresh audit requires exactly one box or explicit empty annotation")
            kinds = {a[0] for a in ann if a[0] in (1,2)}
            status = "COMPLIANT" if kinds=={1} else "NONCOMPLIANT" if kinds=={2} else "REVIEW"
            rows.append((p,g,status,boxes[0][1:]))
    for status in STATUSES:
        if not any(r[2]==status for r in rows):
            raise ValueError("Fresh audit must include every label status and non-box images")
    if len({g for _,g,s,_ in rows if s!="NO_BOX"}) < 3:
        raise ValueError("At least three previously unseen physical boxes required")
    return rows

def run(args):
    if args.report.exists():
        raise FileExistsError("A frozen audit report must not be overwritten")
    if digest(args.weights) != args.expected_sha256.lower():
        raise ValueError("Checkpoint differs from frozen SHA-256")
    rows = audit_inputs(args.root,args.manifest,args.old_root,args.old_manifest)
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    from engine_v3 import ParcelDetectorEngine
    # Freeze both detector and deployed optional guard; no threshold search.
    os.environ["PARCELVISION_V4_DETECTOR"] = str(args.weights.resolve())
    os.environ["PARCELVISION_V4_CONDITION"] = "none"
    engine = ParcelDetectorEngine(device=args.device)
    if engine.supervised is None:
        raise RuntimeError("V4 detector not loaded")
    analyzer = engine.supervised.experimental_analyzer
    guard_hash = None
    if analyzer is not None and getattr(analyzer,"available",False):
        guard_hash = digest(Path(analyzer.weights_path))
    if (guard_hash or "none") != args.expected_guard_sha256.lower():
        raise ValueError("Guard weights differ from frozen configuration")
    cm = {s:dict.fromkeys((*STATUSES,"MISSED_BOX","WRONG_BOX"),0) for s in STATUSES}
    groups = {s:set() for s in STATUSES}
    timings = []
    extra_fp = 0
    for p,g,gt,box in rows:
        groups[gt].add(g)
        with Image.open(p) as im:
            frame = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")),cv2.COLOR_RGB2BGR)
        h,w = frame.shape[:2]
        start = time.perf_counter()
        objs,_ = engine.supervised.inspect(frame,conf=.30,condition_mode="ai_clip")
        timings.append((time.perf_counter()-start)*1000)
        if gt=="NO_BOX":
            pred = "NO_BOX" if not objs else "WRONG_BOX"
            extra_fp += len(objs)
        elif not objs:
            pred = "MISSED_BOX"
        else:
            x,y,bw,bh = box
            xyxy = [(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]
            matches = sorted(objs,key=lambda o:iou(o["bbox"],xyxy),reverse=True)
            if iou(matches[0]["bbox"],xyxy)<.5:
                pred = "WRONG_BOX"
                extra_fp += len(matches)
            else:
                pred = matches[0]["label_status"]
                extra_fp += len(matches)-1
        cm[gt][pred] += 1
    if digest(args.weights)!=args.expected_sha256.lower():
        raise RuntimeError("Checkpoint changed during audit")
    report = {
        "protocol":"fresh_real_one_box_v1",
        "detector_sha256":args.expected_sha256.lower(),
        "guard_sha256":guard_hash,
        "manifest_sha256":digest(args.manifest),
        "old_manifest_sha256":digest(args.old_manifest),
        "confidence":.30,
        "match_iou":.5,
        "image_count":len(rows),
        "physical_group_count":len({g for _,g,_,_ in rows}),
        "groups_per_status":{s:len(v) for s,v in groups.items()},
        "confusion_matrix":cm,
        "exact_match_rate":sum(cm[s][s] for s in STATUSES)/len(rows),
        "unmatched_predicted_boxes":extra_fp,
        "mean_photo_inference_ms":float(np.mean(timings)),
        "p95_photo_inference_ms":float(np.percentile(timings,95)),
        "appearance_accuracy":None,
        "limitations":"Group identity and near-duplicate provenance require human verification; no conveyor timing or condition classifier evaluation. Do not tune using this set."
    }
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifest","old-root","old-manifest","weights","report"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--expected-sha256",required=True)
    p.add_argument("--expected-guard-sha256",required=True,help="SHA-256 of deployed CLIP guard or literal none")
    p.add_argument("--device",default="mps")
    run(p.parse_args())
