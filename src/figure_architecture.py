"""Architecture figure: vehicular fog scenario (left) + extended A-CIDS pipeline (right).
Own colour theme (12 Nov): navy #1F3A5F, teal #2A9D8F, sand #E9C46A, coral #E76F51 (+ light tints).
Usage: python -m src.figure_architecture [out.png]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, Arc

NAVY, TEAL, SAND, CORAL = "#1F3A5F", "#2A9D8F", "#E9C46A", "#E76F51"
NAVY_L, TEAL_L, SAND_L, CORAL_L, GREY_L = "#D6E0EC", "#D4EFEC", "#FBF0D3", "#FADBD2", "#EEF1F4"


def box(ax, x, y, w, h, text, fc, ec=NAVY, ls="-", fs=5.9, bold=False, color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.12)


def arrow(ax, x0, y0, x1, y1, color=NAVY, ls="-", lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))


def car_top(ax, x, y, color, ghost=False):
    """Top view of a car driving to the right (equal-aspect axes, inches)."""
    w, h = 0.34, 0.16
    if ghost:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="none",
                                    ec=CORAL, lw=0.8, ls=(0, (2.5, 1.5))))
        return
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=color, ec=NAVY, lw=0.6))
    ax.add_patch(FancyBboxPatch((x + 0.205, y + 0.025), 0.055, h - 0.05, boxstyle="round,pad=0,rounding_size=0.015",
                                fc="#1B2A3A", ec="none", alpha=0.75))   # windscreen
    ax.add_patch(FancyBboxPatch((x + 0.045, y + 0.03), 0.04, h - 0.06, boxstyle="round,pad=0,rounding_size=0.012",
                                fc="#1B2A3A", ec="none", alpha=0.6))    # rear window
    for yy in (y + 0.025, y + h - 0.025):                                 # headlights
        ax.add_patch(Circle((x + w - 0.012, yy), 0.010, fc="#FFF6D5", ec="none"))


def server(ax, x, y):
    for i in range(3):
        ax.add_patch(FancyBboxPatch((x, y + i * 0.105), 0.42, 0.085, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=NAVY, ec=NAVY, lw=0.5))
        for k in range(3):
            ax.add_patch(Circle((x + 0.05 + k * 0.04, y + i * 0.105 + 0.042), 0.011, fc=TEAL if k == 0 else "#8FA3BC", ec="none"))
        ax.plot([x + 0.22, x + 0.37], [y + i * 0.105 + 0.042] * 2, color="#8FA3BC", lw=0.8)


def sensor(ax, x, y):
    ax.add_patch(Circle((x, y), 0.045, fc=SAND, ec=NAVY, lw=0.6))
    for r in (0.085, 0.125):
        ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=30, theta2=150, color=NAVY, lw=0.6))


def scenario(fig):
    W, H = 1.62, 2.32                               # panel size in inches (equal aspect)
    ax = fig.add_axes([0.004, 0.035, W / 7.2, H / 2.5]); ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.01, 0.01), W - 0.02, H - 0.02, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=GREY_L, ec=NAVY, lw=0.6))
    ax.text(W / 2, H - 0.13, "Vehicular fog network", ha="center", fontsize=6.3, color=NAVY, fontweight="bold")
    # road (two lanes)
    ax.add_patch(Rectangle((0.06, 0.12), W - 0.12, 0.62, fc="#5B6770", ec="none"))
    for xx in np.arange(0.10, W - 0.15, 0.22):
        ax.add_patch(Rectangle((xx, 0.425), 0.12, 0.018, fc="white", ec="none"))
    for yy in (0.12, 0.722):
        ax.add_patch(Rectangle((0.06, yy), W - 0.12, 0.018, fc="#C9D1D9", ec="none"))
    car_top(ax, 0.13, 0.52, TEAL)
    car_top(ax, 0.70, 0.20, TEAL)
    car_top(ax, 1.20, 0.20, TEAL)
    car_top(ax, 1.15, 0.52, CORAL)                 # attacker
    car_top(ax, 0.66, 0.54, None, ghost=True)      # falsified position
    ax.annotate("", xy=(1.005, 0.62), xytext=(1.14, 0.60),
                arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.7, ls="--", mutation_scale=6))
    ax.text(1.32, 0.88, "attacker:\nfalse position", ha="center", fontsize=5.0, color=CORAL, fontweight="bold", linespacing=1.0)
    # RSU
    ax.plot([0.36, 0.36], [0.80, 1.28], color=NAVY, lw=1.4, solid_capstyle="butt")
    ax.plot([0.30, 0.42], [0.80, 0.80], color=NAVY, lw=1.4)
    ax.add_patch(FancyBboxPatch((0.33, 1.28), 0.06, 0.07, boxstyle="round,pad=0,rounding_size=0.01", fc=TEAL, ec=NAVY, lw=0.5))
    for r in (0.11, 0.17):
        ax.add_patch(Arc((0.36, 1.315), 2 * r, 2 * r, theta1=-40, theta2=40, color=TEAL, lw=0.7))
        ax.add_patch(Arc((0.36, 1.315), 2 * r, 2 * r, theta1=140, theta2=220, color=TEAL, lw=0.7))
    ax.text(0.36, 1.47, "RSU", ha="center", fontsize=5.4, color=NAVY)
    for (cx, cy, col) in [(0.30, 0.68, TEAL), (0.87, 0.36, TEAL), (1.32, 0.68, CORAL)]:
        ax.plot([cx, 0.36], [cy, 1.25], color=col, lw=0.6, ls=(0, (1, 1.5)))
    ax.text(0.80, 1.02, "BSMs", ha="center", fontsize=5.0, color=NAVY, style="italic")
    # fog node and IoT
    server(ax, 1.05, 1.36)
    ax.text(1.26, 1.30, "fog node (A-CIDS)", ha="center", va="top", fontsize=5.2, color=NAVY, fontweight="bold")
    ax.annotate("", xy=(1.03, 1.50), xytext=(0.47, 1.38), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.7, mutation_scale=6))
    sensor(ax, 0.30, 1.86); sensor(ax, 0.58, 1.86)
    ax.text(0.44, 1.70, "IoT devices", ha="center", fontsize=5.0, color=NAVY)
    ax.annotate("", xy=(1.03, 1.62), xytext=(0.70, 1.84), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.7, mutation_scale=6))
    ax.text(0.86, 1.82, "flows", ha="left", fontsize=5.0, color=NAVY, style="italic")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/analysis/figures/fig_architecture.png"
    fig, ax = plt.subplots(figsize=(7.2, 2.5)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    scenario(fig)
    arrow(ax, 0.228, 0.5, 0.245, 0.5)
    box(ax, 0.245, 0.31, 0.072, 0.38, "Record\n\nIDs, IPs,\ntime stamps,\nlabel\nremoved", GREY_L, fs=5.6)
    ys = [0.70, 0.42, 0.14]
    pre = [("Log-style text\n(categorical)", NAVY_L, NAVY), ("Causal window\nK=10 (sender /\nsource IP)", TEAL_L, TEAL),
           ("Serialisation\n\"The <col>\nis <val>.\"", SAND_L, "#B8902E")]
    enc = [("RoBERTa-base\n(frozen)\nmean pool, 768-d", NAVY_L, NAVY), ("TCN (self-\nsupervised)\nnext step, 64-d", TEAL_L, TEAL),
           ("FLAN-T5 encoder\n(frozen) layer 6\nmean pool, 768-d", SAND_L, "#B8902E")]
    for y, (t1, c1, e1), (t2, c2, e2) in zip(ys, pre, enc):
        ls = (0, (3, 1.5)) if c1 == SAND_L else "-"
        arrow(ax, 0.317, 0.5, 0.332, y + 0.08)
        box(ax, 0.332, y, 0.092, 0.16, t1, c1, ec=e1, ls=ls)
        arrow(ax, 0.428, y + 0.08, 0.443, y + 0.08)
        box(ax, 0.445, y, 0.100, 0.16, t2, c2, ec=e2, ls=ls)
        arrow(ax, 0.545, y + 0.08, 0.565, 0.5)
    ax.text(0.438, 0.055, "TabLLM branch (this work)", ha="center", fontsize=5.8, style="italic", color="#8A6A1F")
    box(ax, 0.565, 0.35, 0.068, 0.30, "Fusion\nz-score\n/ sqrt(d)\nconcat\n(M1-M4)", TEAL_L, ec=TEAL, fs=5.6)
    steps = [("UMAP\n64-d", NAVY, "white"), ("VAE\nlatent 32\ntop-16", NAVY, "white"),
             ("FEIF\n100 trees\ndepth 10\neps 0.05", CORAL, "white"), ("Threshold\n\u03bc + 2\u03c3\n(validation\nscores)", GREY_L, "black")]
    x = 0.650
    for t, c, tc in steps:
        arrow(ax, x - 0.017, 0.5, x, 0.5)
        wd = 0.058 if not t.startswith("Threshold") else 0.066
        box(ax, x, 0.37, wd, 0.26, t, c, ec=NAVY, fs=5.6, color=tc, bold=c != GREY_L); x += wd + 0.017
    arrow(ax, x - 0.017, 0.5, x - 0.002, 0.5)
    ax.text(x, 0.5, "Normal /\nAttack", va="center", fontsize=6.0, fontweight="bold", color=NAVY)
    ax.text(0.77, 0.69, "identical in all experiments; fitted on training data only", ha="center", fontsize=5.6, style="italic", color=NAVY)
    ax.plot([0.645, 0.905], [0.66, 0.66], color=NAVY, lw=0.5, ls=":")
    fig.tight_layout(pad=0.1); fig.savefig(out, dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
