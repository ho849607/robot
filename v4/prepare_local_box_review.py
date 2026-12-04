"""Prepare private Drive box crops and a CSV for manual condition review."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from PIL import Image, ImageOps
from train_supervised import pairs, stem, read_rows
from prepare_hf_box_dataset import write_csv

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--drive-dir",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--existing-manifest",type=Path,help="V2 original image manifest with name/parcel_id/source")
    a=p.parse_args()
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
    write_csv(out/"local_review.csv",rows)
    print(f"Prepared {len(rows)} private crops; no condition labels inferred.")
    print("Open crops and CSV, fill class (box_normal/box_defect), physical group (local_ prefix), rights and confirmed=yes only after review.")
    print("Unclear, occluded or non-box images remain confirmed=no. Keep genuinely new boxes for separate real holdout.")
    print(out/"local_review.csv")

if __name__=="__main__":
    main()
