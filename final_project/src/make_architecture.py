"""Draw the system framework diagram used in the report (results/architecture.png)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import RESULTS


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333"))


def main():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    box(ax, 0.1, 1.9, 1.3, 0.8, "Webcam\nframe", "#e8eef7")
    box(ax, 1.8, 1.9, 1.5, 0.8, "Face detection\n(OpenCV Haar)\n+ crop", "#e8eef7")
    box(ax, 3.8, 3.3, 2.3, 0.9, "Face embedding CNN\nResNet-18 → 256-d\n(ArcFace / CE / triplet)", "#d9ead3")
    box(ax, 3.8, 1.85, 2.3, 0.9, "Liveness CNN\nResNet-18, real vs spoof\n(112×112 crop ×1.4)", "#f4cccc")
    box(ax, 3.8, 0.4, 2.3, 0.9, "Emotion CNN\nResNet-18, 7 classes\n(64×64 grayscale)", "#fff2cc")
    box(ax, 6.6, 3.3, 1.9, 0.9, "Gallery match\ncosine ≥ threshold\n→ name / Unknown", "#d9ead3")
    box(ax, 6.6, 1.85, 1.9, 0.9, "Temporal smoothing\n(12-frame votes,\nmean P(real))", "#eeeeee")
    box(ax, 6.6, 0.4, 1.9, 0.9, "Expression\nchallenge\n(innovation)", "#fff2cc")
    box(ax, 9.0, 2.6, 1.9, 1.6, "GUI\nname · LIVE/SPOOF\nemotion icon\nregister prompt", "#e8eef7")
    box(ax, 9.0, 0.4, 1.9, 1.6, "Attendance log\n(CSV) + daily\nmood analytics", "#e8eef7")
    arrow(ax, 1.4, 2.3, 1.8, 2.3)
    for y in (3.75, 2.3, 0.85):
        arrow(ax, 3.3, 2.3, 3.8, y)
        arrow(ax, 6.1, y, 6.6, y)
    arrow(ax, 8.5, 3.75, 9.0, 3.6)
    arrow(ax, 8.5, 2.3, 9.0, 3.0)
    arrow(ax, 8.5, 0.85, 9.0, 1.2)
    arrow(ax, 9.95, 2.6, 9.95, 2.0)
    fig.tight_layout()
    fig.savefig(RESULTS / "architecture.png", dpi=170)


if __name__ == "__main__":
    main()
