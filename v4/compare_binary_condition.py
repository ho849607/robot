"""Evaluate two frozen binary classifiers on exactly the same real holdout."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from train_binary_condition import CLASSES

def load_rows(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["path"] = (manifest.parent / row["image"]).resolve()
        row["class"] = CLASSES[row["class"].strip().lower()]
        row["group"] = row["group"].strip()
        if not row["group"] or row["confirmed"].strip().lower() not in {"yes","true","1"}:
            raise ValueError("Unreviewed row")
        with Image.open(row["path"]) as img:
            im = ImageOps.exif_transpose(img).convert("RGB")
            row["hash"] = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    return rows

def evaluate(weights, rows, device):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if set(model.names.values()) != {"box_normal", "box_defect"}:
        raise ValueError("Expected binary classifier")
    matrix = Counter()
    latencies = []
    for row in rows:
        with Image.open(row["path"]) as img:
            im = ImageOps.exif_transpose(img).convert("RGB")
            start = time.perf_counter()
            p = model.predict(im, imgsz=224, device=device, verbose=False)[0]
            latencies.append((time.perf_counter()-start)*1000)
        pred = p.names[p.probs.top1] if float(p.probs.top1conf) >= .80 else "REVIEW"
        matrix[(row["class"], pred)] += 1
    n = len(rows)
    tp = matrix["box_defect", "box_defect"]
    tn = matrix["box_normal", "box_normal"]
    fp = matrix["box_normal", "box_defect"]
    fn = matrix["box_defect", "box_normal"]
    rev_d = matrix["box_defect", "REVIEW"]
    rev_n = matrix["box_normal", "REVIEW"]
    def ratio(a,b):
        return a/b if b else None
    return {"weights":str(weights), "images":n, "groups":len({r["group"] for r in rows}),
            "confusion":{f"{a}/{b}":matrix[a,b] for a in ("box_normal","box_defect") for b in ("box_normal","box_defect","REVIEW")},
            "accuracy_including_review_as_miss":ratio(tp+tn,n),
            "defect_recall_including_review_as_miss":ratio(tp,tp+fn+rev_d),
            "normal_specificity_including_review_as_miss":ratio(tn,tn+fp+rev_n),
            "defect_precision":ratio(tp,tp+fp), "defect_f1_including_review_as_miss":ratio(2*tp,2*tp+fp+fn+rev_d),
            "coverage":ratio(n-rev_d-rev_n,n), "mean_photo_predict_ms":sum(latencies)/n}

def main():
    p=argparse.ArgumentParser()
    for name in ("public-manifest","mixed-manifest","test-manifest","public-weights","mixed-weights","out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    rows=load_rows(a.test_manifest)
    if not rows or any(r["source"]!="real" or r["split"]!="test" for r in rows):
        raise ValueError("Holdout must be reviewed real test images")
    if len({r["hash"] for r in rows}) != len(rows):
        raise ValueError("Duplicate holdout photos")
    for cls in ("box_normal","box_defect"):
        if len({r["group"] for r in rows if r["class"]==cls})<2:
            raise ValueError("Need at least two distinct real groups per class")
    for path in (a.public_manifest,a.mixed_manifest):
        seen=[r for r in load_rows(path) if r["split"] in {"train","val"}]
        if ({r["group"] for r in rows}&{r["group"] for r in seen} or
            {r["hash"] for r in rows}&{r["hash"] for r in seen}):
            raise ValueError(f"Holdout leakage against {path}")
    result={"threshold":.80,"public_only":evaluate(a.public_weights,rows,a.device),
            "mixed":evaluate(a.mixed_weights,rows,a.device),
            "note":"Same real holdout, supplied group and exact decoded image checks; near duplicates require manual audit. Photo prediction time is not camera end-to-end latency."}
    with a.out.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
