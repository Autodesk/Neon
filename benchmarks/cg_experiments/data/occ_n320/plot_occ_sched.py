#!/usr/bin/env python3
"""OCC efficiency: CudaCopy vs NCCL, Greedy vs NeonBfs."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = [
    ("none", "No OCC", "#f4a6a6"),
    ("standard", "Standard OCC", "#9ec9e8"),
    ("extended", "Extended OCC", "#a8d5a2"),
    ("two_way_extended", "Two-Way Extended OCC", "#c59bdb"),
]
GPUS = list(range(1, 9))


def load_mdofs(pattern: str) -> dict[str, dict[int, float]]:
    data = {tag: {} for tag, *_ in MODES}
    for path in glob.glob(pattern):
        with open(path) as f:
            d = json.load(f)
        g = int(d["system"]["gpu_count"])
        ov = d["config"]["overlap"].replace("-", "_")
        if ov in data:
            data[ov][g] = float(d["results"]["mdofs"])
    return data


def efficiency(data: dict[str, dict[int, float]]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for tag, _, _ in MODES:
        missing = [g for g in GPUS if g not in data[tag]]
        if missing:
            raise SystemExit(f"missing {tag} gpus={missing} in {list(data[tag])}")
        base = data[tag][1]
        out[tag] = [data[tag][g] / (g * base) for g in GPUS]
    return out


def plot_panel(ax, eff, title, ymin, show_ylabel, show_legend):
    x = np.arange(len(GPUS), dtype=float)
    n = len(MODES)
    width = 0.18
    offsets = (np.arange(n) - (n - 1) / 2.0) * width
    for i, (tag, label, color) in enumerate(MODES):
        ax.bar(
            x + offsets[i],
            eff[tag],
            width=width * 0.95,
            color=color,
            edgecolor="#333333",
            linewidth=0.6,
            label=label,
        )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Number of GPUs")
    if show_ylabel:
        ax.set_ylabel("Efficiency")
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in GPUS])
    ax.set_ylim(ymin, 1.02)
    ticks = [t for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if t >= ymin - 1e-9]
    ax.set_yticks(ticks)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#bbbbbb")
    if show_legend:
        ax.legend(loc="upper right", frameon=True, fontsize=7)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/data")
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/out/occ_efficiency_n320_schedulers.png"

    panels = [
        ("cudacopy_greedy", "CudaCopy · Greedy", 0.25, "cg-dense-occ-n320-g*-*.json"),
        ("cudacopy_bfs", "CudaCopy · NeonBfs", 0.25, "cg-dense-occ-n320-g*-*.json"),
        ("nccl_greedy", "NCCL · Greedy", 0.5, "cg-occ-n320-g*-*.json"),
        ("nccl_bfs", "NCCL · NeonBfs", 0.5, "cg-occ-n320-g*-*.json"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=160)
    for ax, (subdir, title, ymin, pat) in zip(axes.ravel(), panels):
        data = load_mdofs(str(root / subdir / pat))
        eff = efficiency(data)
        print(title)
        for tag, *_ in MODES:
            print(" ", tag, [f"{e:.3f}" for e in eff[tag]])
        plot_panel(ax, eff, title, ymin, show_ylabel=True, show_legend=(subdir == "nccl_bfs"))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
