#!/usr/bin/env python3
"""Download a subset of the MedQuAD dataset via sparse git checkout.

MedQuAD (https://github.com/abachaa/MedQuAD) is a public collection of
~47k medical Q&A pairs curated from NIH-affiliated sources. We only pull
the collections listed in src.config.MEDQUAD_COLLECTIONS to keep the
local index small enough to build in minutes on a laptop.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_RAW_DIR, MEDQUAD_COLLECTIONS, MEDQUAD_DIR

REPO_URL = "https://github.com/abachaa/MedQuAD.git"


def run(cmd, cwd=None):
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    if MEDQUAD_DIR.exists() and any(MEDQUAD_DIR.glob("*_QA")):
        print(f"MedQuAD already present at {MEDQUAD_DIR}, skipping download.")
        return

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    run([
        "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
        REPO_URL, str(MEDQUAD_DIR),
    ])
    run(["git", "sparse-checkout", "set", *MEDQUAD_COLLECTIONS], cwd=str(MEDQUAD_DIR))
    print(f"Downloaded collections {MEDQUAD_COLLECTIONS} into {MEDQUAD_DIR}")


if __name__ == "__main__":
    main()
