"""Prepare private Drive box crops and a CSV for manual condition review."""
from __future__ import annotations
import argparse
import csv
import re
from pathlib import Path
from PIL import Image, ImageOps
from train_supervised import pairs, stem, read_rows
from prepare_hf_box_dataset import write_csv

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--drive-dir",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--existing-manifest",type=Path,help="V2 original image manifest with name/parcel_id/source")
    p.add_argument("--include-dented",action="store_true",help="Prepare synthetic dented examples as unconfirmed train candidates")
    p.add_argument("--detector",type=Path,help="V4 detector required for --include-dented and additional unannotated photos; crops class 0")
    a=p.parse_args()
    if a.include_dented and (not a.detector or not a.detector.is_file()):
        p.error("--include-dented requires --detector /path/to/label_detector_best.pt")
    if a.out.exists():
        raise FileExistsError(a.out)
    data=pairs(a.drive_dir)
    groups={}
    if a.existing_manifest:
        for r in read_rows(a.existing_manifest):
            if r.get("source")=="new" and r.get("parcel_id") and r.get("name"):
                groups[stem(r["name"])]="local_"+r["parcel_id"]
    out=a.out.resolve()
    out.mkdir(parents=True)
    crops=out/"crops"
    crops.mkdir()
    rows=[]
    for image,label,ann in data:
        boxes=[r for r in ann if r[0]==0]
        if len(boxes)!=1:
            print("Skipped multi-box annotation:",image.name)
            continue
        _,x,y,w,h=boxes[0]
        with Image.open(image) as img:
            im=ImageOps.exif_transpose(img).convert("RGB")
            bw,bh=im.size
            box=(max(0,round((x-w/2)*bw)),max(0,round((y-h/2)*bh)),
                 min(bw,round((x+w/2)*bw)),min(bh,round((y+h/2)*bh)))
            crop=im.crop(box)
            crop.thumbnail((768,768))
            name=image.stem+".png"
            crop.save(crops/name)
        rows.append({"image":"crops/"+name,"class":"","group":groups.get(stem(image.name),""),
                     "source":"real","split":"train","confirmed":"no","license":""})
    extra_folder=a.drive_dir/"박스 추가 촬영_20261204_검토용"
    if extra_folder.is_dir() and not a.detector:
        p.error("Additional unannotated box photos require --detector to crop the box")
    if a.detector and (extra_folder.is_dir() or a.include_dented):
        from ultralytics import YOLO
        detector=YOLO(str(a.detector))
        if detector.names.get(0)!="box":
            raise ValueError("Detector class 0 must be box")
        candidates=[]
        if extra_folder.is_dir():
            candidates.extend((image,"real") for image in sorted(extra_folder.iterdir()))
        if a.include_dented:
            candidates.extend((image,"synthetic") for image in sorted((a.drive_dir/"dented").iterdir()))
        for image,source_type in candidates:
            if image.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}:
                continue
            lineage=re.search(r"gen_(\d+)",image.stem,re.I) if source_type=="synthetic" else None
            if source_type=="synthetic" and not lineage:
                print("Skipped synthetic photo without source lineage:",image.name)
                continue
            with Image.open(image) as original:
                im=ImageOps.exif_transpose(original).convert("RGB")
            prediction=detector.predict(im,conf=.30,imgsz=640,verbose=False)[0]
            boxes=prediction.boxes
            indices=[] if boxes is None else [i for i,c in enumerate(boxes.cls.tolist()) if int(c)==0]
            if len(indices)!=1:
                print("Skipped photo without one box:",image.name)
                continue
            x1,y1,x2,y2=map(int,boxes.xyxy[indices[0]].tolist())
            crop=im.crop((max(0,x1),max(0,y1),min(im.width,x2),min(im.height,y2)))
            if min(crop.size)<12:
                continue
            crop.thumbnail((768,768))
            name=("dented_" if lineage else "extra_")+image.stem+".png"
            crop.save(crops/name)
            rows.append({"image":"crops/"+name,"class":"",
                         "group":("local_synthetic_gen_"+lineage.group(1)) if lineage else "",
                         "source":"synthetic" if lineage else "real",
                         "split":"train","confirmed":"no","license":""})
    write_csv(out/"local_review.csv",rows)
    print(f"Prepared {len(rows)} private crops; no condition labels inferred.")
    print("Open crops and CSV, fill class (box_normal/box_defect), physical group (local_ prefix), rights and confirmed=yes only after review.")
    print("Shipping labels remain visible in review crops; their position is not a condition label. Synthetic photos are train-only; wet-only photos are excluded.")
    print("Unclear, occluded or non-box images remain confirmed=no. Keep genuinely new boxes for separate real holdout.")
    print(out/"local_review.csv")

if __name__=="__main__":
    main()
