"""Download a pinned research checkpoint locally; never commit its weights."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

REPO = "cvtechniques/PackageDamage"
REVISION = "fd5c4690b6c81b3ed9658b61ee690d8478f0ccdf"
SHA256 = "84c9b943672e676f32c97dc36a81aae8766bdd96646e1b5e552de17aebca289c"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "models" / "package_damage_public_best.pt")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    dest = args.out.resolve()
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Existing checkpoint differs from pinned public model: {dest}")
        print(dest)
        return
    path = Path(hf_hub_download(REPO, "best.pt", repo_type="model", revision=REVISION))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Public checkpoint checksum mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
    print(dest)


if __name__ == "__main__":
    main()
