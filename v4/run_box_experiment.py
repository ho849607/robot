"""Run research-only supervised box experiments without touching existing models."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from compare_binary_condition import evaluate, load_rows

HERE=Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--detector",required=True,type=Path)
    p.add_argument("--device",default="mps")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--hf-dir",type=Path)
    p.add_argument("--local-reviewed",type=Path)
    p.add_argument("--accept-noncommercial",action="store_true")
    p.add_argument("--accept-anomaly-label-mismatch",action="store_true")
    a=p.parse_args()
    if not a.accept_anomaly_label_mismatch:
        p.error("HF anomaly 'bad' includes unassembled flat cardboard; do not train it as physical box damage")
    if not a.accept_noncommercial:
        p.error("Noncommercial research only: explicitly accept dataset terms")
    out=a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    data=out/"data"
    opts=["--out",data,"--detector",a.detector.resolve(),"--device",a.device,
          "--accept-noncommercial","--accept-anomaly-label-mismatch"]
    if a.hf_dir:
        opts+=["--hf-dir",a.hf_dir.resolve()]
    if a.local_reviewed:
        opts+=["--local-reviewed",a.local_reviewed.resolve()]
    run("prepare_hf_box_dataset.py",*opts)
    result={"research_only":True,"dataset_audit":str(data/"source_audit.json"),
            "threshold":.80,"condition_verified":False,"robot_ready":False}
    for name in (["public","mixed"] if a.local_reviewed else ["public"]):
        manifest=data/(name+".csv")
        dest=out/name
        run("train_binary_condition.py","--manifest",manifest,"--out",dest,
            "--device",a.device,"--epochs",a.epochs)
        best=dest/"runs"/"binary"/"weights"/"best.pt"
        result[name]=evaluate(best,load_rows(data/"hf_holdout.csv"),a.device)
        result[name]["checkpoint_sha256"]=hashlib.sha256(best.read_bytes()).hexdigest()
        result[name]["manifest_sha256"]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    result["limitations"]="New grouped HF cropped-photo holdout, not the original benchmark; not independent local camera evaluation. Detector misses are reported in source_audit.json. No accuracy or verification claim before execution. Do not publish noncommercial weights or private data without checking rights."
    (out/"experiment_report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    print("Use PARCELVISION_V4_CONDITION=<checkpoint path> to test; no existing model overwritten.")

if __name__=="__main__":
    main()
