"""Build a private normal-box reference bank from local box crops.

The reference embeddings go into a local Windows ZIP, never the public repo.
Hold out the IMG_85 series from the reference bank for a development check.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v3/scripts"))
from condition_analyzer import ParcelConditionAnalyzer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "v4/models/normal_reference.npz")
    args = p.parse_args()
    photos = [path for i, path in enumerate(sorted(args.crops.glob("IMG_*.png")))
              if path.stem.startswith(("IMG_83", "IMG_84")) and i % 5 == 0]
    if len(photos) < 10 or args.out.exists():
        raise ValueError("At least ten reference crops and a new output path are required")
    analyzer = ParcelConditionAnalyzer(device="cpu")
    if not analyzer.available:
        raise RuntimeError(analyzer.error)
    images = [cv2.imread(str(path)) for path in photos]
    if any(im is None for im in images):
        raise ValueError("Reference crop could not be decoded")
    embeddings = analyzer.encode_crops_batch(images, [True] * len(images)).cpu().numpy()
    digests = np.array([hashlib.sha256(path.read_bytes()).hexdigest() for path in photos])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, embeddings=embeddings.astype(np.float32), source_sha256=digests)
    print(f"Wrote {len(photos)} private normal-reference embeddings: {args.out}")


if __name__ == "__main__":
    main()
