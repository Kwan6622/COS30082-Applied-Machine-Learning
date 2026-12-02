"""Compare trained models, draw figures for the report, choose the deployed face model.

    python src/evaluate.py
Writes results/summary.md, results/*.png and models/face_config.json.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from common import MODELS, RESULTS, save_json

NAMES = {"face_ce": "Classification (softmax CE)", "face_triplet": "Metric learning (triplet)",
         "face_arcface": "ArcFace (additive angular margin)"}
METRICS = {"cosine": "Cosine similarity", "euclidean": "Euclidean (raw)",
           "euclidean_l2norm": "Euclidean (L2-normalised)"}


def main():
    lines = ["# Results summary", "", "## Face verification (verification_pairs_val.txt)", "",
             "| Model | " + " | ".join(f"AUC {v}" for v in METRICS.values()) +
             " | Val acc | Test acc | Best epoch | Train min |",
             "|---" * (len(METRICS) + 5) + "|"]
    best, best_auc = None, -1
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for tag, nice in NAMES.items():
        jf = RESULTS / f"{tag}.json"
        if not jf.exists():
            continue
        s = json.loads(jf.read_text())
        sc = np.load(RESULTS / f"{tag}_scores.npz")
        y = sc["y"]
        row = [f"{s['auc'][m]:.4f}" for m in METRICS]
        lines.append(f"| {nice} | " + " | ".join(row) +
                     f" | {s.get('val_acc', float('nan')):.4f} | {s.get('test_acc', float('nan')):.4f}"
                     f" | {s['best_epoch']} | {s['train_minutes']:.0f} |")
        for m in ("cosine", "euclidean"):
            fpr, tpr, _ = roc_curve(y, sc[m])
            axes[0].plot(fpr, tpr, ls="-" if m == "cosine" else "--",
                         label=f"{nice.split(' (')[0]} - {m} (AUC {s['auc'][m]:.3f})")
        h = s["history"]
        axes[1].plot([r["epoch"] for r in h], [r["auc_cosine"] for r in h], marker="o", label=nice)
        if s["auc"]["cosine"] > best_auc:
            best_auc, best = s["auc"]["cosine"], tag
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC - face verification")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Epoch", ylabel="Val pairs AUC (cosine)", title="Verification AUC during training")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "face_roc.png", dpi=150)

    if best:
        sc = np.load(RESULTS / f"{best}_scores.npz")
        fpr, tpr, thr = roc_curve(sc["y"], sc["cosine"])
        j = int(np.argmax(tpr - fpr))                  # Youden's J (max TPR - FPR)
        k = int(np.searchsorted(fpr, 0.01, side="right") - 1)  # operating point at FPR <= 1%
        cfg = {"best_model": best, "auc_cosine": best_auc, "threshold": float(thr[k]),  # strict: FPR <= 1%
               "threshold_youden": float(thr[j]), "tpr_at_youden": float(tpr[j]), "fpr_at_youden": float(fpr[j]),
               "threshold_fpr1": float(thr[k]), "tpr_at_fpr1": float(tpr[k])}
        save_json(cfg, MODELS / "face_config.json")
        lines += ["", f"Deployed model: **{NAMES[best]}**, cosine threshold {cfg['threshold']:.3f} (FPR<=1%); "
                      f"(Youden J: TPR {cfg['tpr_at_youden']:.3f}, FPR {cfg['fpr_at_youden']:.3f}); "
                      f"TPR@FPR=1%: {cfg['tpr_at_fpr1']:.3f}"]

    for task in ("emotion", "liveness"):
        jf = RESULTS / f"{task}.json"
        if not jf.exists():
            continue
        s = json.loads(jf.read_text())
        lines += ["", f"## {task.capitalize()}", "", f"Test accuracy: {s['test_acc']:.4f}"]
        if task == "liveness":
            lines.append(f"Test AUC {s['test_auc']:.4f}, APCER {s['APCER']:.4f}, BPCER {s['BPCER']:.4f}, "
                         f"ACER {s['ACER']:.4f}")
        lines += ["", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for c in s["classes"]:
            r = s["report"][c]
            lines.append(f"| {c} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |")
        cm = np.array(s["confusion"])
        cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
        im = ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax[0].set_xticks(range(len(s["classes"])), s["classes"], rotation=45, ha="right")
        ax[0].set_yticks(range(len(s["classes"])), s["classes"])
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax[0].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                           color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
        ax[0].set(xlabel="Predicted", ylabel="True", title=f"{task}: normalised confusion matrix")
        fig.colorbar(im, ax=ax[0], fraction=0.046)
        h = s["history"]
        ax[1].plot([r["epoch"] for r in h], [r["loss"] for r in h], label="train loss")
        ax2 = ax[1].twinx()
        ax2.plot([r["epoch"] for r in h], [r["val_acc"] for r in h], color="tab:orange", label="val acc")
        ax[1].set(xlabel="Epoch", ylabel="Loss", title=f"{task}: training curve")
        ax2.set_ylabel("Validation accuracy")
        l1, n1 = ax[1].get_legend_handles_labels()
        l2, n2 = ax2.get_legend_handles_labels()
        ax[1].legend(l1 + l2, n1 + n2, loc="center right", fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / f"{task}_eval.png", dpi=150)
        if task == "liveness":
            sc = np.load(RESULTS / "liveness_scores.npz")
            fpr, tpr, _ = roc_curve(sc["y"], sc["p"])
            plt.figure(figsize=(4.5, 4))
            plt.plot(fpr, tpr, label=f"AUC {roc_auc_score(sc['y'], sc['p']):.3f}")
            plt.plot([0, 1], [0, 1], "k:")
            plt.xlabel("FPR (spoof accepted)")
            plt.ylabel("TPR (real accepted)")
            plt.title("Liveness ROC (anti-spoofing test shard)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(RESULTS / "liveness_roc.png", dpi=150)
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
