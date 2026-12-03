"""Google Colab GPU 학습용 번들 ZIP 생성기 (export_colab_bundle.py).

개인정보 보호 원칙:
  - 원본(raw_data)은 포함하지 않고, 운송장 마스킹이 적용된 processed/ 데이터 및
    dataset/, dataset_parcel/, scripts/, reports/, requirements.txt 만 묶어 생성한다.
  - 아직 마스킹 확인(verified)이 안 된 이미지가 있으면 경고를 출력한다.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from common import MANIFEST_CSV, PII_MASKS_JSON, ROOT, read_csv, read_json


INCLUDE_DIRS = ["scripts", "processed", "dataset", "dataset_parcel", "reports"]
INCLUDE_FILES = ["requirements.txt", "README.md"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "ParcelVision_colab_bundle.zip")
    args = ap.parse_args()

    masks = read_json(PII_MASKS_JSON, default={})
    unverified = [k for k, v in masks.items() if v.get("status") != "verified"]
    if unverified:
        print(f"[주의] 운송장 마스킹이 자동(auto) 상태인 이미지가 {len(unverified)}장 있습니다.")
        print("       외부(Colab/Drive) 업로드 전 results/pii_preview 또는 mask_pii.py --interactive 로 개인정보 마스킹 여부를 꼭 확인하세요.")

    ok_imgs = {f"{r['uid']}.jpg" for r in read_csv(MANIFEST_CSV) if r.get("status") == "ok"}

    count = 0
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in INCLUDE_FILES:
            p = ROOT / fname
            if p.exists():
                zf.write(p, f"ParcelVision/{fname}")
                count += 1
        for dname in INCLUDE_DIRS:
            d = ROOT / dname
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                    if p.parent == ROOT / "processed" / "images" and p.name not in ok_imgs:
                        continue  # 제외된 유사중복/저품질 이미지는 번들에 포함하지 않아 용량 및 개인정보 노출 최소화
                    rel = p.relative_to(ROOT).as_posix()
                    zf.write(p, f"ParcelVision/{rel}")
                    count += 1
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Colab 업로드용 번들 생성 완료: {args.out} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
