"""Download the public datasets with the Kaggle API (needs ~/.kaggle/kaggle.json).

    python src/download_data.py
Face:     11-785 Fall 2020 HW2P2 (classification_data, verification_data, pairs)
Emotion:  FER-2013 (msambare/fer2013)
Liveness: LCC-FASD (faber24/lcc-fasd)
"""
import subprocess
import sys
import zipfile
from pathlib import Path

from common import DATA

KAGGLE = [sys.executable, "-m", "kaggle"]
JOBS = [
    ("face", ["competitions", "download", "-c", "11-785-fall-20-homework-2-part-2"]),
    ("fer2013", ["datasets", "download", "-d", "msambare/fer2013"]),
    ("LCC_FASD", ["datasets", "download", "-d", "faber24/lcc-fasd"]),
]


def main():
    only = set(sys.argv[1:])
    for name, cmd in JOBS:
        if only and name not in only:
            continue
        out = DATA / name
        if out.exists() and (any(out.rglob("*.jpg")) or any(out.rglob("*.png"))):
            print(f"[skip] {name} already present")
            continue
        out.mkdir(parents=True, exist_ok=True)
        print(f"[download] {name}")
        subprocess.run(KAGGLE + cmd + ["-p", str(out)], check=True)
        for z in out.glob("*.zip"):
            print(f"[unzip] {z.name}")
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
            z.unlink()


if __name__ == "__main__":
    main()
