"""Locate and load the Kaggle face dataset (classification_data / verification_data)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import DATA, list_image_folder, load_images

FACE_SIZE = 64


def find_face_root() -> Path:
    """Folder that contains classification_data/ and verification_pairs_val.txt."""
    for p in sorted(DATA.rglob("verification_pairs_val.txt")):
        if (p.parent / "classification_data").exists() or any(p.parent.rglob("classification_data")):
            return p.parent
    raise FileNotFoundError("Face dataset not found under data/. Run scripts/download_data.py")


def _cls_dir(root: Path) -> Path:
    c = root / "classification_data"
    if c.exists():
        return c
    return next(root.rglob("classification_data"))


def load_split(split: str, class_names=None):
    """split in {train_data, val_data, test_data}. Labels are mapped to train classes."""
    root = _cls_dir(find_face_root())
    d = root / split
    paths, labels, classes = list_image_folder(d)
    if class_names is not None and classes != class_names:
        idx = {c: i for i, c in enumerate(class_names)}
        labels = np.array([idx.get(classes[l], -1) for l in labels])
        classes = class_names
    imgs = load_images(paths, FACE_SIZE, cache_name=f"face_{split}")
    return imgs, labels, classes


def load_verification_pairs(fname: str = "verification_pairs_val.txt"):
    root = find_face_root()
    rows = [l.split() for l in (root / fname).read_text().strip().splitlines()]
    a = [r[0] for r in rows]
    b = [r[1] for r in rows]
    y = np.array([int(r[2]) for r in rows]) if len(rows[0]) > 2 else None
    uniq = sorted(set(a) | set(b))

    def resolve(rel):
        p = root / rel
        if p.exists():
            return p
        hits = list(root.rglob(Path(rel).name))
        return hits[0]

    paths = [resolve(u) for u in uniq]
    imgs = load_images(paths, FACE_SIZE, cache_name=f"face_{Path(fname).stem}")
    index = {u: i for i, u in enumerate(uniq)}
    ia = np.array([index[x] for x in a])
    ib = np.array([index[x] for x in b])
    return imgs, ia, ib, y
