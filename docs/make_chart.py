"""Draw docs/img/quality-latency.png from the server A column of RETRIEVAL-STUDY.md."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
SETUPS = [  # name, p95 ms, nDCG@10, label offset in points, alignment
    ("Dense only", 483, 0.578, (11, -4), "left"),
    ("Lexical only", 549, 0.417, (11, -4), "left"),
    ("Hybrid, 4 terms", 744, 0.588, (0, -20), "center"),
    ("Hybrid, 6 terms (chosen)", 805, 0.599, (0, 12), "center"),
    ("Hybrid, 12 terms", 1248, 0.602, (0, 12), "center"),
]


def main():
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11})
    figure, axes = plt.subplots(figsize=(8, 4.4), dpi=200)
    for name, latency, quality, offset, align in SETUPS:
        chosen = "chosen" in name
        axes.scatter(latency, quality, s=110 if chosen else 70, zorder=3, linewidths=2,
                     color=BLUE if chosen else "#9a9a9a", edgecolors="white")
        axes.annotate(name, (latency, quality), xytext=offset, textcoords="offset points",
                      ha=align, color=INK, fontweight="semibold" if chosen else "normal")
    axes.set(xlim=(300, 1400), ylim=(0.38, 0.66), yticks=[0.4, 0.45, 0.5, 0.55, 0.6, 0.65])
    axes.set_xticks([400, 600, 800, 1000, 1200, 1400],
                    ["400", "600", "800", "1,000", "1,200", "1,400"])
    axes.set_xlabel("p95 latency, ms (lower is better)", color=MUTED, labelpad=8)
    axes.set_ylabel("nDCG@10 (higher is better)", color=MUTED, labelpad=8)
    axes.tick_params(colors=MUTED, length=0)
    axes.grid(color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    figure.suptitle("Six lexical terms score about the same as twelve",
                    x=0.02, ha="left", color=INK, fontweight="semibold", fontsize=13)
    figure.tight_layout()
    figure.savefig(Path(__file__).parent / "img" / "quality-latency.png")


if __name__ == "__main__":
    main()
