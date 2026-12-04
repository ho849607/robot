"""Train binary box appearance classifier on reviewed, cropped images.

CSV columns: image,class,group,source,split,confirmed,license
Class: box_normal or box_defect (Roboflow names accepted).
Group: physical parcel or original pre-augmentation image ID, globally unique.
Source: real or synthetic; split: train, val, test. Synthetic only in train.
Do not auto-download datasets or publish weights; review usage rights first.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps

CLASSES = {"box_normal": "box_normal", "box_defect": "box_defect",
           "undamagedpackages": "box_normal", "damagedpackages": "box_defect"}

def prepare(manifest: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    groups, hashes, rows = {}, {}, []
    counts, real_groups = Counter(), {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            cls = CLASSES.get(r["class"].strip().lower())
            split, source = r["split"].strip(), r["source"].strip()
            group = r["group"].strip()
            if (not cls or split not in {"train", "val", "test"} or
                source not in {"real", "synthetic"} or not group or
                r["confirmed"].strip().lower() not in {"yes", "true", "1"} or
                not r["license"].strip()):
                raise ValueError(f"Unreviewed or invalid row: {r}")
            if source == "synthetic" and split != "train":
                raise ValueError("Synthetic data must stay in train")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Group leakage: {group}")
            path = (manifest.parent / r["image"]).resolve()
            with Image.open(path) as img:
                im = ImageOps.exif_transpose(img).convert("RGB")
                digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate decoded image: {path} and {hashes[digest]}")
            hashes[digest] = str(path)
            counts[(split, cls)] += 1
            if source == "real":
                real_groups.setdefault((split, cls), set()).add(group)
            rows.append((path, cls, split, digest))
    for split in ("train", "val", "test"):
        for cls in ("box_normal", "box_defect"):
            if len(real_groups.get((split, cls), set())) < 2:
                raise ValueError(f"Need at least two independent real groups: {split}/{cls}")
    out.mkdir(parents=True)
    for path, cls, split, digest in rows:
        dest = out / split / cls / (digest + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as img:
            ImageOps.exif_transpose(img).convert("RGB").save(dest)
    audit = {"images": {f"{s}/{c}": n for (s,c), n in counts.items()},
             "real_groups": {f"{s}/{c}":len(g) for (s,c),g in real_groups.items()},
             "note":"Exact decoded image and supplied group checks only; manually check near-duplicates and source provenance."}
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    print(json.dumps(prepare(args.manifest, args.out), indent=2))
    if args.prepare_only:
        return
    from ultralytics import YOLO
    model = YOLO("yolov8n-cls.pt")
    model.train(data=str(args.out.resolve()), epochs=args.epochs, imgsz=224,
                device=args.device, seed=42, project=str(args.out.resolve() / "runs"),
                name="binary", exist_ok=False)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    frozen = YOLO(str(best))
    metrics = frozen.val(data=str(args.out.resolve()), split="test", device=args.device)
    print("Experimental checkpoint:", best)
    print("Independent held-out split metrics:", metrics.results_dict)
    print("Review errors and validate on fresh camera images before selecting this checkpoint.")
    print("No production checkpoint was overwritten.")

if __name__ == "__main__":
    main()
