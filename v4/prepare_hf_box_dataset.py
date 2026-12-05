"""Local research-only dataset preparation. Original HF split is for one-class
anomaly detection (1 train, 552 test); this creates a NEW supervised benchmark.
The original test set is not preserved as an official benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps

DATASET = "Gabriel8/cardboard-box-anomaly-detection"
LICENSE = "CC-BY-NC-SA-4.0"
FIELDS = ["image", "class", "group", "source", "split", "confirmed", "license"]
EXT = {".jpg", ".jpeg", ".png"}

def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

def group_splits(rows, seed=42):
    groups = defaultdict(set)
    for row in rows:
        groups[row["group"]].add(row["class"])
    if any(len(classes) != 1 for classes in groups.values()):
        raise ValueError("Conflicting source labels for a physical box; review before splitting")
    rng = random.Random(seed)
    result = {}
    for cls in ("box_normal", "box_defect"):
        keys = sorted(g for g, values in groups.items() if cls in values)
        if len(keys) < 6:
            raise ValueError(f"Insufficient physical boxes: {cls}: {len(keys)}")
        rng.shuffle(keys)
        n_val = max(2, round(len(keys)*.15))
        n_test = max(2, round(len(keys)*.15))
        for i, group in enumerate(keys):
            result[group] = ("test" if i<n_test else
                             "val" if i<n_test+n_val else "train")
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hf-dir", type=Path, help="Existing downloaded HF tree; skip download")
    p.add_argument("--local-reviewed", type=Path, help="Reviewed local single-box crop CSV; train only")
    p.add_argument("--accept-noncommercial", action="store_true")
    p.add_argument("--accept-anomaly-label-mismatch", action="store_true",
                   help="Research only: bad contains unassembled flat cardboard and is NOT physical damage")
    a = p.parse_args()
    if not a.accept_anomaly_label_mismatch:
        p.error("This anomaly dataset contains flat/unassembled cardboard labeled bad; it is unsuitable as box damage ground truth. Use the reviewed damage dataset instead.")
    if not a.accept_noncommercial:
        p.error("Read dataset license and pass --accept-noncommercial for noncommercial research only")
    if a.out.exists():
        raise FileExistsError(a.out)
    if not a.detector.is_file():
        raise FileNotFoundError(a.detector)
    a.out.mkdir(parents=True)
    if a.hf_dir:
        root = a.hf_dir.resolve()
        revision = "local_snapshot_not_verified"
    else:
        from huggingface_hub import HfApi, snapshot_download
        revision = HfApi().dataset_info(DATASET).sha
        root = Path(snapshot_download(DATASET, repo_type="dataset", revision=revision,
                         local_dir=str(a.out / "hf_raw"),
                         allow_patterns=["train/good/*", "test/good/*", "test/bad/*"]))
    rows = []
    for original_split, source_class in (("train","good"), ("test","good"), ("test","bad")):
        folder = root / original_split / source_class
        files = sorted(x for x in folder.iterdir() if x.is_file() and x.suffix.lower() in EXT)
        if not files:
            raise ValueError(f"No images: {folder}")
        for img in files:
            match = re.search(r"_box(\d+)_", img.stem, re.I)
            if not match:
                raise ValueError(f"Cannot identify physical box from {img.name}")
            rows.append({"raw":img, "class":"box_normal" if source_class=="good" else "box_defect",
                         "group":f"hf_box_{int(match.group(1)):03d}", "original_split":original_split})
    if len(rows) != 553 or len({r["group"] for r in rows}) != 43:
        raise ValueError("Source differs from documented 553 images / 43 physical boxes; audit required")
    # Check source group consistency before inference. Allocate the NEW crop-only
    # benchmark after detection eligibility is known, before any classifier training.
    group_splits(rows)
    # Same detector crop at training and deployment; no shipping-label classes.
    from ultralytics import YOLO
    model = YOLO(str(a.detector))
    if model.names.get(0) != "box":
        raise ValueError("Detector class 0 must be box")
    crop_dir = a.out / "crops"
    crop_dir.mkdir()
    dropped, public, hashes = [], [], {}
    for index, r in enumerate(rows, 1):
        if index % 50 == 0 or index == len(rows):
            print(f'Processing {index}/{len(rows)}; accepted={len(public)}, skipped={len(dropped)}', flush=True)
        with Image.open(r["raw"]) as img:
            im = ImageOps.exif_transpose(img).convert("RGB")
            pr = model.predict(im, classes=[0], conf=.30, imgsz=640, device=a.device, verbose=False)[0]
            boxes = pr.boxes
            if boxes is None or len(boxes) != 1:
                dropped.append({"filename":r["raw"].name, "group":r["group"], "reason":"no_unique_box"})
                continue
            x1,y1,x2,y2 = map(int, boxes.xyxy[0].tolist())
            x1,y1,x2,y2 = max(0,x1),max(0,y1),min(im.width,x2),min(im.height,y2)
            if min(x2-x1,y2-y1)<12:
                dropped.append({"filename":r["raw"].name, "group":r["group"], "reason":"tiny_crop"})
                continue
            crop=im.crop((x1,y1,x2,y2))
            crop.thumbnail((768,768))
            key=hashlib.sha256(str(crop.size).encode()+crop.tobytes()).hexdigest()
            if key in hashes:
                if hashes[key] != (r["group"],r["class"]):
                    raise ValueError("Duplicate crop across physical IDs/classes")
                dropped.append({"filename":r["raw"].name,"group":r["group"],"reason":"exact_duplicate"})
                continue
            hashes[key]=(r["group"],r["class"])
            path=crop_dir / (key+".png")
            crop.save(path)
        public.append({"image":str(path.resolve()),"class":r["class"],"group":r["group"],
                       "source":"real","split":"","confirmed":"yes","license":LICENSE})
    # Audit exclusions even if the eligibility gate fails. Never lower the
    # minimum physical-group requirement or silently relabel rejected images.
    eligible_groups = {cls: sorted({r["group"] for r in public if r["class"]==cls})
                       for cls in ("box_normal","box_defect")}
    source_groups = {cls: sorted({r["group"] for r in rows if r["class"]==cls})
                     for cls in ("box_normal","box_defect")}
    detection_audit = {
        "input_images":len(rows), "accepted_crops":len(public),
        "input_by_class":dict(Counter(r["class"] for r in rows)),
        "accepted_by_class":dict(Counter(r["class"] for r in public)),
        "source_groups":source_groups, "eligible_groups":eligible_groups,
        "excluded_groups":{cls:sorted(set(source_groups[cls])-set(eligible_groups[cls])) for cls in source_groups},
        "dropped":dropped,
        "note":"Eligibility based only on fixed detector/crop rules, not classifier predictions. Crop-only benchmark, not end-to-end accuracy."
    }
    (a.out/"detection_audit.json").write_text(json.dumps(detection_audit,indent=2),encoding="utf-8")
    print("Eligible physical groups:", {k:len(v) for k,v in eligible_groups.items()},flush=True)
    print("Detection audit:",a.out/"detection_audit.json",flush=True)
    assignment = group_splits(public)
    for r in public:
        r["split"] = assignment[r["group"]]
    for cls in ("box_normal","box_defect"):
        for split in ("train","val","test"):
            if len({r["group"] for r in public if r["class"]==cls and r["split"]==split})<2:
                raise ValueError(f"Too few detected physical groups: {split}/{cls}; review crops and detector misses")
    write_csv(a.out/"public.csv",public)
    write_csv(a.out/"hf_holdout.csv",[r for r in public if r["split"]=="test"])
    local=[]
    if a.local_reviewed:
        with a.local_reviewed.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                if r["confirmed"].strip().lower() not in {"yes","true","1"}:
                    continue
                if r["class"] not in {"box_normal","box_defect"} or not r["group"].startswith("local_"):
                    raise ValueError("Local row requires reviewed binary class and local_ physical group")
                if r["source"] not in {"real","synthetic"} or r["split"]!="train" or not r["license"].strip():
                    raise ValueError("Local inputs for this comparison must be licensed, reviewed train-only crops")
                r["image"]=str((a.local_reviewed.parent/r["image"]).resolve())
                local.append({k:r[k] for k in FIELDS})
        if not local:
            raise ValueError("No reviewed local photos; do not claim mixed training")
        write_csv(a.out/"mixed.csv",public+local)
    report={"dataset":DATASET,"revision":revision,"license":LICENSE,
            "original_split_counts":dict(Counter(r["original_split"] for r in rows)),
            "new_group_assignment":assignment,"input_images":len(rows),
            "split_policy":"fixed detector eligibility first, then seeded physical-group split",
            "detection_audit":str(a.out/"detection_audit.json"),
            "excluded_groups":detection_audit["excluded_groups"],
            "public_crops":len(public),"local_train_crops":len(local),
            "images_by_split_class":dict(Counter(r["split"]+"/"+r["class"] for r in public)),
            "detector_sha256":hashlib.sha256(a.detector.read_bytes()).hexdigest(),
            "dropped":dropped,
            "limitations":"Source box-level labels are not verified for visible damage in each view. Cropped-only evaluation excludes detector misses; report these separately. New split, not original anomaly benchmark. Review crop quality and near-duplicates."}
    (a.out/"source_audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="dropped"},indent=2))
    print("Review crops and source_audit.json before interpreting results.")

if __name__=="__main__":
    main()
