"""Train a face-embedding CNN with one of three objectives and evaluate verification AUC.

    python src/train_face.py --loss ce       # supervised classification (softmax)
    python src/train_face.py --loss triplet  # metric learning, batch-hard triplet loss
    python src/train_face.py --loss arcface  # additional approach: additive angular margin

Embeddings are taken from the BN-neck layer *before* the classifier. At test time the
similarity of a trial (pair of images) is computed with cosine similarity and with
(negative) Euclidean distance, and ROC-AUC is reported on verification_pairs_val.txt.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common import (DEVICE, MODELS, RESULTS, EmbeddingNet, cosine_lr, env_info, gpu_augment,
                    save_json, seed_everything, to_tensor)
from face_data import load_split, load_verification_pairs


# --------------------------------------------------------------------------- #
# Heads / losses
# --------------------------------------------------------------------------- #
class SoftmaxHead(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.fc = nn.Linear(d, n)

    def forward(self, emb, y=None):
        return self.fc(emb)


class ArcFaceHead(nn.Module):
    """ArcFace: logit = s * cos(theta + m) for the target class (Deng et al., 2019)."""

    def __init__(self, d, n, s=32.0, m=0.4):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n, d) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, y=None):
        # computed in float32 outside autocast: in bfloat16, cos rounds to exactly 1.0 and the
        # angular-margin gradient becomes infinite (NaN loss)
        with torch.autocast("cuda", enabled=False):
            cos = F.linear(F.normalize(emb.float()), F.normalize(self.W.float())).clamp(-1, 1)
            if y is None:
                return cos * self.s
            sin = torch.sqrt((1.0 - cos * cos).clamp_min(1e-6))
            target = cos * math.cos(self.m) - sin * math.sin(self.m)  # cos(theta + m)
            # keep the logit monotonic when theta + m > pi (CosFace-style fallback)
            th, mm = math.cos(math.pi - self.m), math.sin(math.pi - self.m) * self.m
            target = torch.where(cos > th, target, cos - mm)
            onehot = F.one_hot(y, cos.size(1)).bool()
            return torch.where(onehot, target, cos) * self.s


def batch_hard_triplet(emb, y, margin=0.3):
    """Batch-hard triplet loss (Hermans et al., 2017) on L2-normalised embeddings."""
    e = F.normalize(emb.float())
    d = torch.cdist(e, e)  # euclidean distances
    same = y.view(-1, 1) == y.view(1, -1)
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    hardest_pos = (d * (same & ~eye)).max(1).values
    hardest_neg = d.masked_fill(same, float("inf")).min(1).values
    loss = F.relu(hardest_pos - hardest_neg + margin)
    frac_active = (loss > 0).float().mean()
    return loss.mean(), frac_active


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def embed(model, imgs, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = to_tensor(imgs[i:i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            e = model(x) + model(x.flip(3))  # horizontal-flip test-time augmentation
        out.append(e.float().cpu())
    return torch.cat(out).numpy()


def verification_scores(E, ia, ib):
    a, b = E[ia], E[ib]
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    return {
        "cosine": (an * bn).sum(1),
        "euclidean": -np.linalg.norm(a - b, axis=1),          # raw embeddings
        "euclidean_l2norm": -np.linalg.norm(an - bn, axis=1),  # after L2 normalisation
    }


@torch.no_grad()
def classification_acc(model, head, imgs, labels, bs=1024):
    model.eval()
    correct = n = 0
    for i in range(0, len(imgs), bs):
        x = to_tensor(imgs[i:i + bs])
        y = torch.as_tensor(labels[i:i + bs], device=DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits = head(model(x))
        m = y >= 0
        correct += (logits.argmax(1)[m] == y[m]).sum().item()
        n += m.sum().item()
    return correct / max(1, n)


# --------------------------------------------------------------------------- #
def pk_batches(labels, P, K, n_batches, rng):
    by_cls = {}
    for i, c in enumerate(labels):
        by_cls.setdefault(int(c), []).append(i)
    classes = np.array([c for c, v in by_cls.items() if len(v) >= 2])
    for _ in range(n_batches):
        idx = []
        for c in rng.choice(classes, P, replace=False):
            pool = by_cls[c]
            idx.extend(rng.choice(pool, K, replace=len(pool) < K))
        yield np.array(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["ce", "triplet", "arcface"], required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max_classes", type=int, default=0, help="debug: limit identities")
    args = ap.parse_args()
    seed_everything(42)
    print(env_info(), vars(args))

    t0 = time.time()
    Xtr, ytr, classes = load_split("train_data")
    if args.max_classes:
        keep = ytr < args.max_classes
        Xtr, ytr, classes = Xtr[keep], ytr[keep], classes[: args.max_classes]
    Xva, yva, _ = load_split("val_data", classes)
    Xte, yte, _ = load_split("test_data", classes)
    Vimgs, ia, ib, vy = load_verification_pairs()
    print(f"train {Xtr.shape} ids={len(classes)} val {Xva.shape} test {Xte.shape} "
          f"pairs={len(ia)} (load {time.time() - t0:.0f}s)")
    Xtr_t = torch.from_numpy(Xtr)  # shares memory with the numpy array (no 4.7 GB copy)

    model = EmbeddingNet(args.emb).to(DEVICE).to(memory_format=torch.channels_last)
    head = None
    if args.loss == "ce":
        head = SoftmaxHead(args.emb, len(classes)).to(DEVICE)
    elif args.loss == "arcface":
        head = ArcFaceHead(args.emb, len(classes)).to(DEVICE)
    params = list(model.parameters()) + (list(head.parameters()) if head else [])
    lr = args.lr if args.loss != "triplet" else args.lr * 0.5
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    steps_per_epoch = len(Xtr) // args.bs
    sched = cosine_lr(opt, lr, steps_per_epoch * args.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1 if args.loss == "ce" else 0.0)
    rng = np.random.default_rng(0)

    history, best = [], {"auc": -1}
    tag = f"face_{args.loss}"
    for ep in range(1, args.epochs + 1):
        model.train()
        if head:
            head.train()
        te = time.time()
        tot = act = 0.0
        if args.loss == "triplet":
            batches = pk_batches(ytr, args.P, args.K, steps_per_epoch, rng)
        else:
            perm = rng.permutation(len(Xtr))
            batches = (perm[i * args.bs:(i + 1) * args.bs] for i in range(steps_per_epoch))
        for step, idx in enumerate(batches):
            idx_t = torch.from_numpy(np.sort(idx))
            x = to_tensor(Xtr_t[idx_t])
            y = torch.as_tensor(ytr[idx_t.numpy()], device=DEVICE)
            x = gpu_augment(x, pad=4, flip=True, jitter=0.1).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                emb = model(x)
                if args.loss == "triplet":
                    loss, frac = batch_hard_triplet(emb, y, args.margin)
                    act += frac.item()
                else:
                    loss = ce(head(emb, y).float(), y)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):  # safety net: skip a diverging batch
                sched.step()
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
            if step % 200 == 0:
                print(f"  ep{ep} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)

        E = embed(model, Vimgs)
        scores = verification_scores(E, ia, ib)
        aucs = {k: float(roc_auc_score(vy, v)) for k, v in scores.items()}
        rec = {"epoch": ep, "loss": tot / steps_per_epoch, "time_s": time.time() - te,
               "lr": opt.param_groups[0]["lr"], **{f"auc_{k}": v for k, v in aucs.items()}}
        if args.loss == "triplet":
            rec["active_triplets"] = act / steps_per_epoch
        else:
            rec["val_acc"] = classification_acc(model, head, Xva, yva)
        history.append(rec)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        if aucs["cosine"] > best["auc"]:
            best = {"auc": aucs["cosine"], "epoch": ep}
            torch.save({"model": model.state_dict(), "emb": args.emb, "loss": args.loss,
                        "head": head.state_dict() if head else None, "n_classes": len(classes)},
                       MODELS / f"{tag}.pt")

    # final evaluation with the best checkpoint
    ck = torch.load(MODELS / f"{tag}.pt", map_location=DEVICE)
    model.load_state_dict(ck["model"])
    if head:
        head.load_state_dict(ck["head"])
    E = embed(model, Vimgs)
    scores = verification_scores(E, ia, ib)
    summary = {"loss": args.loss, "args": vars(args), "best_epoch": best["epoch"],
               "auc": {k: float(roc_auc_score(vy, v)) for k, v in scores.items()},
               "history": history, "train_minutes": (time.time() - t0) / 60}
    if head:
        summary["val_acc"] = classification_acc(model, head, Xva, yva)
        summary["test_acc"] = classification_acc(model, head, Xte, yte)
    np.savez(RESULTS / f"{tag}_scores.npz", y=vy, **scores)
    save_json(summary, RESULTS / f"{tag}.json")
    print("FINAL", {k: v for k, v in summary.items() if k != "history"})


if __name__ == "__main__":
    main()
