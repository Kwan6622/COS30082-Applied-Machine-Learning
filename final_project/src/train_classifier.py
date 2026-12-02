"""Train the emotion (FER-2013) or liveness (HF anti-spoofing face crops, LCC-FASD fallback, + own webcam data) classifier.

    python src/train_classifier.py --task emotion
    python src/train_classifier.py --task liveness

Both fine-tune an ImageNet ResNet-18 (stride-1 stem) end-to-end with label-smoothed,
class-balanced cross-entropy, SGD + cosine schedule, and GPU-side augmentation.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             accuracy_score)

from common import (DATA, DEVICE, MODELS, RESULTS, Classifier, cosine_lr, env_info, gpu_augment,
                    list_image_folder, load_images, save_json, seed_everything, to_tensor)

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def _find_dir(*names) -> Path:
    for n in names:
        hits = sorted(p for p in DATA.rglob(n) if p.is_dir())
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {DATA}")


def _decode_parquet(files, img_col, size, gray, cache_name):
    """Decode image bytes stored in HuggingFace parquet files -> (N,size,size,3) uint8."""
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    from common import CACHE
    tables = [pq.read_table(f) for f in files]
    cols = {c: sum((t.column(c).to_pylist() for t in tables), []) for c in tables[0].column_names}
    f = CACHE / f"{cache_name}_{size}.npy"
    fk = CACHE / f"{cache_name}_{size}_keep.npy"
    imgs = cols.pop(img_col)
    if f.exists() and fk.exists():
        keep = np.load(fk)
        return np.load(f), {c: [v[i] for i in np.flatnonzero(keep)] for c, v in cols.items()}
    out = np.empty((len(imgs), size, size, 3), np.uint8)
    keep = np.zeros(len(imgs), bool)

    def job(i):
        if imgs[i] is None or not imgs[i].get("bytes"):
            return  # a few rows of the HF set have no image
        im = cv2.imdecode(np.frombuffer(imgs[i]["bytes"], np.uint8),
                          cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if im is None:
            return
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        out[i] = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB if gray else cv2.COLOR_BGR2RGB)
        keep[i] = True

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(job, range(len(imgs)), chunksize=256))
    del imgs
    if not keep.all():
        print(f"{cache_name}: skipped {int((~keep).sum())} rows without a valid image")
    out = out[keep]
    np.save(f, out)
    np.save(fk, keep)
    return out, {c: [v[i] for i in np.flatnonzero(keep)] for c, v in cols.items()}


def load_emotion(size):
    pq_dir = DATA / "fer2013"
    if (pq_dir / "train.parquet").exists():  # HuggingFace mirror of FER-2013 (official splits)
        names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        remap = np.array([EMOTIONS.index(n) for n in names])
        splits = []
        for s in ("train", "valid", "test"):
            X, cols = _decode_parquet([pq_dir / f"{s}.parquet"], "image", size, True, f"fer_{s}")
            splits.append((X, remap[np.array(cols["label"])]))
        return splits[0], splits[1], splits[2], EMOTIONS
    root = _find_dir("fer2013")
    tr = root / "train" if (root / "train").exists() else next(root.rglob("train"))
    te = tr.parent / "test"
    p, y, cls = list_image_folder(tr)
    pt, yt, _ = list_image_folder(te)
    X = load_images(p, size, gray=True, cache_name="fer_train")
    Xt = load_images(pt, size, gray=True, cache_name="fer_test")
    # hold out 10% of train for model selection; FER test set is reported once at the end
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    nv = len(X) // 10
    vi, ti = perm[:nv], perm[nv:]
    return (X[ti], y[ti]), (X[vi], y[vi]), (Xt, yt), cls


def _liveness_split(d: Path, size, tag):
    """Folder with real/ and spoof/ subfolders -> label 1 = real (live), 0 = spoof."""
    paths, labels = [], []
    for sub, lab in (("real", 1), ("spoof", 0)):
        s = next((x for x in d.iterdir() if x.is_dir() and x.name.lower() == sub), None)
        if s is None:
            continue
        fs = [f for f in s.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        paths += fs
        labels += [lab] * len(fs)
    X = load_images(paths, size, cache_name=tag)
    return X, np.array(labels, dtype=np.int64)


def load_liveness(size):
    hf = DATA / "antispoof_hf"
    if hf.exists() and list(hf.glob("*.parquet")):
        # face-crop anti-spoofing set (HF nguyenkhoa/antispoofing; labels 0=live, 1=spoof).
        # Split by shard so that train / val / test come from different parts of the set.
        shards = sorted(hf.glob("*.parquet"))
        parts = {"train": shards[:-2], "val": shards[-2:-1], "test": shards[-1:]}
        out = []
        for k, fs in parts.items():
            X, cols = _decode_parquet(fs, "cropped_image", size, False, f"spoof_{k}")
            out.append((X, 1 - np.array(cols["labels"], dtype=np.int64)))  # 1 = real
        (Xtr, ytr), (Xdv, ydv), (Xev, yev) = out
    else:
        tr = _find_dir("LCC_FASD_training")
        dv = _find_dir("LCC_FASD_development")
        ev = _find_dir("LCC_FASD_evaluation")
        Xtr, ytr = _liveness_split(tr, size, "lcc_train")
        Xdv, ydv = _liveness_split(dv, size, "lcc_dev")
        Xev, yev = _liveness_split(ev, size, "lcc_eval")
    custom = DATA / "liveness_custom"  # own webcam captures from collect_liveness.py
    if custom.exists() and any(custom.rglob("*.jpg")):
        Xc, yc = _liveness_split(custom, size, None)
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(Xc))
        nv = max(1, len(Xc) // 5)
        Xtr = np.concatenate([Xtr] + [Xc[perm[nv:]]] * 3)  # oversample own domain
        ytr = np.concatenate([ytr] + [yc[perm[nv:]]] * 3)
        Xdv = np.concatenate([Xdv, Xc[perm[:nv]]])
        ydv = np.concatenate([ydv, yc[perm[:nv]]])
        print(f"added {len(Xc)} own webcam images (real={int(yc.sum())})")
    return (Xtr, ytr), (Xdv, ydv), (Xev, yev), ["spoof", "real"]


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = to_tensor(X[i:i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            p = model(x).float().softmax(1) + model(x.flip(3)).float().softmax(1)
        out.append((p / 2).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["emotion", "liveness"], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=5e-4)
    args = ap.parse_args()
    seed_everything(42)
    print(env_info(), vars(args))
    t0 = time.time()
    if args.task == "emotion":
        size, epochs = 64, args.epochs or 30
        (X, y), (Xv, yv), (Xt, yt), cls = load_emotion(size)
        aug = dict(pad=4, flip=True, jitter=0.2, rotate=12, erase=0.4, scale=(0.9, 1.1))
    else:
        size, epochs = 112, args.epochs or 10
        (X, y), (Xv, yv), (Xt, yt), cls = load_liveness(size)
        aug = dict(pad=8, flip=True, jitter=0.15, rotate=10, erase=0.2, scale=(0.85, 1.15))
    print(f"{args.task}: train {X.shape} val {Xv.shape} test {Xt.shape} classes {cls} "
          f"(load {time.time() - t0:.0f}s)")

    counts = np.bincount(y, minlength=len(cls))
    w = torch.tensor((counts.sum() / (len(cls) * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w.to(DEVICE), label_smoothing=0.1)
    model = Classifier(len(cls)).to(DEVICE).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd,
                          nesterov=True)
    spe = len(X) // args.bs
    sched = cosine_lr(opt, args.lr, spe * epochs, warmup=300)
    Xt_pin = torch.from_numpy(X)
    rng = np.random.default_rng(0)
    best, hist = -1, []
    for ep in range(1, epochs + 1):
        model.train()
        te, tot = time.time(), 0.0
        perm = rng.permutation(len(X))
        for s in range(spe):
            idx = np.sort(perm[s * args.bs:(s + 1) * args.bs])
            x = gpu_augment(to_tensor(Xt_pin[idx]), **aug).contiguous(memory_format=torch.channels_last)
            yy = torch.as_tensor(y[idx], device=DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                loss = crit(model(x).float(), yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        pv = predict(model, Xv)
        acc = accuracy_score(yv, pv.argmax(1))
        rec = {"epoch": ep, "loss": tot / spe, "val_acc": acc, "time_s": time.time() - te}
        if args.task == "liveness":
            rec["val_auc"] = roc_auc_score(yv, pv[:, 1])
        hist.append(rec)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        score = rec.get("val_auc", acc)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "classes": cls, "size": size,
                        "gray": args.task == "emotion"}, MODELS / f"{args.task}.pt")

    model.load_state_dict(torch.load(MODELS / f"{args.task}.pt", map_location=DEVICE)["model"])
    pt = predict(model, Xt)
    pred = pt.argmax(1)
    summary = {"task": args.task, "args": vars(args), "epochs": epochs, "classes": cls,
               "n_train": int(len(X)), "n_val": int(len(Xv)), "n_test": int(len(Xt)),
               "test_acc": accuracy_score(yt, pred),
               "confusion": confusion_matrix(yt, pred).tolist(),
               "report": classification_report(yt, pred, target_names=cls, output_dict=True),
               "history": hist, "train_minutes": (time.time() - t0) / 60}
    if args.task == "liveness":
        # ISO/IEC 30107-3 style error rates with "real" as the positive (bona fide) class
        real = yt == 1
        p_real = pt[:, 1]
        summary["test_auc"] = roc_auc_score(yt, p_real)
        thr = 0.5
        summary["APCER"] = float((p_real[~real] >= thr).mean())  # spoof accepted as real
        summary["BPCER"] = float((p_real[real] < thr).mean())     # real rejected as spoof
        summary["ACER"] = (summary["APCER"] + summary["BPCER"]) / 2
        np.savez(RESULTS / "liveness_scores.npz", y=yt, p=p_real)
    save_json(summary, RESULTS / f"{args.task}.json")
    print("FINAL", {k: v for k, v in summary.items() if k not in ("history", "report")})


if __name__ == "__main__":
    main()
