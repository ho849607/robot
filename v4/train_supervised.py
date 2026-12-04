"""ParcelVision V4 supervised dataset builder and training entrypoint."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, re, shutil, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".heic"}
NAMES = {0:"box", 1:"label_top", 2:"label_side"}
CONDITIONS = {"box_normal", "box_dent", "box_tear", "box_wet"}
SPLITS = ("train", "val", "test")
FIELDS = ["image", "group", "split", "source", "condition", "confirmed"]
FOLDERS = ("택배박스사진", "봉지 택배 앞면", "봉지 택배 뒷면", "wet", "dented")

def norm(s): return unicodedata.normalize("NFC", str(s))
def stem(s): return norm(Path(s).stem).casefold()
def folder(root, name):
    found = [p for p in root.iterdir() if p.is_dir() and norm(p.name)==name]
    if len(found)!=1: raise ValueError(f"Folder missing/ambiguous: {name}")
    return found[0]
def images(p): return sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXT)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read_rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def write_rows(p, rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
def parse_label(path):
    rows=[]
    for n,line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(),1):
        if not line.strip(): continue
        parts=line.split()
        if len(parts)!=5: raise ValueError(f"{path.name}:{n}: expected YOLO 5 fields")
        c=int(parts[0]); x,y,w,h=map(float,parts[1:])
        if c not in NAMES or not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0 or min(x-w/2,y-h/2)<-0.001 or max(x+w/2,y+h/2)>1.001:
            raise ValueError(f"{path.name}:{n}: invalid class or normalized bbox")
        rows.append((c,x,y,w,h))
    if not any(r[0]==0 for r in rows): raise ValueError(f"{path.name}: missing whole-box annotation")
    return rows
def pairs(root):
    im=images(folder(root,FOLDERS[0])); labs=list(folder(root,"labels_box_top_side").glob("*.txt"))
    def index(xs):
        out={}
        for p in xs:
            k=stem(p.name)
            if k in out: raise ValueError(f"Duplicate basename: {p}")
            out[k]=p
        return out
    a,b=index(im),index(labs)
    if set(a)!=set(b): raise ValueError(f"Unpaired: images={sorted(set(a)-set(b))}, labels={sorted(set(b)-set(a))}")
    return [(a[k],b[k],parse_label(b[k])) for k in sorted(a)]
def init_manifest(root, dest, existing):
    physical={}
    if existing and existing.is_file():
        for r in read_rows(existing):
            if r.get("source")=="new" and r.get("parcel_id"):
                physical[stem(r.get("name",""))]="real_"+r["parcel_id"]
    rows=[]
    for fname in FOLDERS:
        for p in images(folder(root,fname)):
            synthetic=bool(re.search(r"gen_|aug\d|_r\d+c\d+",p.stem,re.I))
            m=re.search(r"gen_(\d+)",p.stem,re.I)
            # Synthetic lineage stays train-only; unconfirmed folder labels are not ground truth.
            g=("synthetic_"+fname+"_"+m.group(1)) if synthetic and m else ""
            if fname==FOLDERS[0]: g=physical.get(stem(p.name),"")
            rows.append(dict(image=str(p.relative_to(root)),group=g,split="train" if synthetic else "",
                 source="synthetic" if synthetic else ("real" if fname==FOLDERS[0] and g else "real_unverified"),
                 condition={"wet":"box_wet","dented":"box_dent"}.get(fname,""),confirmed="no"))
    if dest.exists(): raise FileExistsError(f"Will not overwrite: {dest}")
    write_rows(dest,rows)
    print(f"Created {dest}: {len(rows)} images. Confirm physical group/split/source and condition labels.")
def load_manifest(root, path):
    rows={}
    for r in read_rows(path):
        p=(root/r["image"]).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file(): raise ValueError(f"Invalid image: {r['image']}")
        if p in rows: raise ValueError(f"Duplicate manifest image: {p}")
        rows[p]=r
    return rows
def check_assignments(entries, require_real=True):
    groups={}; hashes={}
    for p,r in entries:
        g,sp=r["group"].strip(),r["split"].strip()
        if not g or sp not in SPLITS: raise ValueError(f"Physical group and split required: {p.name}")
        if g in groups and groups[g]!=sp: raise ValueError(f"Group leakage: {g}")
        groups[g]=sp
        h=digest(p)
        if h in hashes and hashes[h]!=sp: raise ValueError(f"Exact duplicate leakage: {p.name}")
        hashes[h]=sp
        if sp!="train" and require_real and r["source"]!="real":
            raise ValueError(f"Validation/test must be verified real images: {p.name}")
    if set(groups.values())!=set(SPLITS): raise ValueError("All three splits require independent physical groups")
def choose_box_splits(boxes, manifest):
    # Use explicit groups, not frame-level randomization. Respect existing assignments.
    gs=defaultdict(list)
    for p,lab,ann in boxes:
        r=manifest.get(p.resolve())
        if not r or not r["group"].strip(): raise ValueError(f"Missing physical group: {p.name}")
        gs[r["group"]].append((p,r,ann))
    if len(gs)<3: raise ValueError("Need at least 3 independent physical box groups")
    if any(r["split"] for a in gs.values() for p,r,ann in a):
        if any(not r["split"] for a in gs.values() for p,r,ann in a): raise ValueError("Set split on all box rows or none")
        return
    # Exhaustive assignment for small datasets; deterministic bounded search for larger ones.
    keys=sorted(gs)
    if len(keys)>10: raise ValueError("More than 10 groups: specify splits explicitly")
    best=None
    total=sum(len(v) for v in gs.values())
    for assignment in itertools.product(SPLITS,repeat=len(keys)):
        if set(assignment)!=set(SPLITS): continue
        counts=Counter(); classes=defaultdict(set)
        for k,sp in zip(keys,assignment):
            counts[sp]+=len(gs[k])
            for _,_,ann in gs[k]: classes[sp].update(x[0] for x in ann)
        if any(classes[sp]!=set(NAMES) for sp in SPLITS): continue
        score=sum(abs(counts[sp]/total-target) for sp,target in zip(SPLITS,(.7,.15,.15)))
        if best is None or score<best[0]: best=(score,assignment)
    if best is None: raise ValueError("No group split covers all 3 classes. Collect independent labeled boxes.")
    for k,sp in zip(keys,best[1]):
        for p,r,ann in gs[k]: r["split"]=sp
def write_image(src,dst):
    from PIL import Image,ImageOps
    if src.suffix.lower()==".heic":
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(src) as im:
        # Drive labels were visually checked against EXIF-transposed examples.
        ImageOps.exif_transpose(im).convert("RGB").save(dst,quality=95)
def prepare(root, manifest_path, out, task):
    if out.exists(): raise FileExistsError(f"Use new output directory: {out}")
    manifest=load_manifest(root,manifest_path)
    box=pairs(root)
    if task=="det":
        choose_box_splits(box,manifest)
        entries=[(p,manifest[p.resolve()]) for p,_,_ in box]
        check_assignments(entries)
        cls=defaultdict(Counter)
        for p,lab,ann in box: cls[manifest[p.resolve()]["split"]].update(a[0] for a in ann)
        if any(set(cls[sp])!=set(NAMES) for sp in SPLITS): raise ValueError("Each split must cover every detection class")
        for sp in SPLITS:
            (out/"images"/sp).mkdir(parents=True)
            (out/"labels"/sp).mkdir(parents=True)
        for p,lab,ann in box:
            sp=manifest[p.resolve()]["split"]; name=stem(p.name)
            write_image(p,out/"images"/sp/(name+".jpg"))
            shutil.copyfile(lab,out/"labels"/sp/(name+".txt"))
        import yaml
        (out/"data.yaml").write_text(yaml.safe_dump(dict(path=str(out.resolve()),train="images/train",val="images/val",test="images/test",names=NAMES)),encoding="utf-8")
    else:
        entries=[(p,r) for p,r in manifest.items() if r["confirmed"].lower()=="yes" and r["condition"] in CONDITIONS]
        check_assignments(entries)
        # Prevent train/val/test crossover of physical boxes across the two tasks.
        box_groups=defaultdict(set)
        for p,_,_ in box:
            r=manifest.get(p.resolve())
            if r and r["group"] and r["split"]: box_groups[r["group"]].add(r["split"])
        for p,r in entries:
            if r["group"] in box_groups and box_groups[r["group"]]!={r["split"]}: raise ValueError("Cross-task physical group leakage")
        cls=defaultdict(Counter)
        for p,r in entries: cls[r["split"]][r["condition"]]+=1
        active=set(cls["train"])
        if "box_normal" not in active or len(active)<2 or any(set(cls[sp])!=active for sp in SPLITS):
            raise ValueError("Require confirmed NORMAL and defect classes in all splits; no invented labels")
        for sp in SPLITS:
            for c in active: (out/sp/c).mkdir(parents=True)
        lookup={p.resolve():ann for p,_,ann in box}
        from PIL import Image,ImageOps
        for i,(p,r) in enumerate(entries):
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert("RGB")
                ann=lookup.get(p.resolve())
                if ann:
                    boxes=[a for a in ann if a[0]==0]
                    if len(boxes)!=1: raise ValueError(f"Condition needs one parcel: {p.name}")
                    _,x,y,w,h=boxes[0]; iw,ih=im.size
                    im=im.crop((max(0,int((x-w/2)*iw)),max(0,int((y-h/2)*ih)),min(iw,int((x+w/2)*iw)),min(ih,int((y+h/2)*ih))))
                im.save(out/r["split"]/r["condition"]/f"{i:04d}_{stem(p.name)}.jpg",quality=95)
    report={"task":task,"images":dict(Counter(r["split"] for _,r in entries)),"classes":{k:dict(v) for k,v in cls.items()},"groups":{sp:sorted({r["group"] for _,r in entries if r["split"]==sp}) for sp in SPLITS}}
    (out/"audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    write_rows(out/"split_manifest.csv",[r for _,r in entries])
    write_rows(out/"resolved_manifest.csv",list(manifest.values()))
    print(json.dumps(report,indent=2,ensure_ascii=False))
def train(data, task, output, device, epochs):
    from ultralytics import YOLO
    if output.exists(): raise FileExistsError(output)
    if not (data/"audit.json").is_file(): raise ValueError("Run prepare first")
    cfg=str(data/"data.yaml") if task=="det" else str(data)
    model=YOLO("yolov8n.pt" if task=="det" else "yolov8n-cls.pt")
    model.train(data=cfg,epochs=epochs,imgsz=640 if task=="det" else 224,batch=8,device=device,seed=42,workers=0,project=str(output.parent),name=output.name,exist_ok=False,patience=15)
    best=output/"weights"/"best.pt"
    if not best.is_file(): raise RuntimeError("No best checkpoint")
    # Test split is never used for model selection; evaluate after training.
    result=YOLO(str(best)).val(data=cfg,split="test",device=device,imgsz=640 if task=="det" else 224,workers=0,project=str(output),name="heldout_test")
    metrics={str(k):float(v) for k,v in result.results_dict.items()}
    (output/"heldout_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(metrics)
def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("init"); a.add_argument("--root",type=Path,required=True); a.add_argument("--manifest",type=Path,required=True); a.add_argument("--existing-manifest",type=Path)
    a=sub.add_parser("prepare"); a.add_argument("--root",type=Path,required=True); a.add_argument("--manifest",type=Path,required=True); a.add_argument("--out",type=Path,required=True); a.add_argument("--task",choices=["det","condition"],required=True)
    a=sub.add_parser("train"); a.add_argument("--data",type=Path,required=True); a.add_argument("--task",choices=["det","condition"],required=True); a.add_argument("--out",type=Path,required=True); a.add_argument("--device",default="mps"); a.add_argument("--epochs",type=int,default=50)
    args=ap.parse_args()
    if args.cmd=="init":
        b=pairs(args.root); print("Image/label pairs:",len(b),"classes:",dict(Counter(a[0] for _,_,ann in b for a in ann)))
        init_manifest(args.root,args.manifest,args.existing_manifest)
    elif args.cmd=="prepare": prepare(args.root,args.manifest,args.out,args.task)
    else: train(args.data,args.task,args.out,args.device,args.epochs)
if __name__=="__main__": main()
