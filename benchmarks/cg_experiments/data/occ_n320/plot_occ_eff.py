#!/usr/bin/env python3
"""Fig.8-style OCC efficiency bars for CudaCopy (peeraccess) and NCCL transports."""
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
        if ov not in data:
            continue
        data[ov][g] = float(d["results"]["mdofs"])
    return data


def efficiency(
    data: dict[str, dict[int, float]],
    *,
    shared_baseline: bool = True,
) -> dict[str, list[float]]:
    """Parallel efficiency mdofs(g)/(g·mdofs₁).

    With shared_baseline (Neon Fig.8 style), every OCC mode uses the same 1-GPU
    reference — prefer ``none`` then ``standard``, else the mean of available
    g=1 points — so OCC bars are comparable to a single serial baseline.
    """
    for tag, _, _ in MODES:
        missing = [g for g in GPUS if g not in data[tag]]
        if missing:
            raise SystemExit(f"missing runs for overlap={tag}: gpus={missing}")
    if shared_baseline:
        if 1 in data["none"]:
            base = data["none"][1]
        elif 1 in data["standard"]:
            base = data["standard"][1]
        else:
            bases = [data[tag][1] for tag, _, _ in MODES if 1 in data[tag]]
            base = sum(bases) / len(bases)
    out: dict[str, list[float]] = {}
    for tag, _, _ in MODES:
        b = base if shared_baseline else data[tag][1]
        out[tag] = [data[tag][g] / (g * b) for g in GPUS]
    return out


def plot_panel(
    ax,
    eff: dict[str, list[float]],
    title: str,
    show_ylabel: bool,
    ymin: float,
) -> None:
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
    ax.set_title(title, fontsize=11)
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


def main() -> None:
    cudacopy_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/cudacopy")
    nccl_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "/data/nccl")
    out_path = sys.argv[3] if len(sys.argv) > 3 else "/out/occ_efficiency_n320_vs_gpus.png"

    cudacopy = load_mdofs(str(cudacopy_dir / "cg-dense-occ-n320-g*-*.json"))
    nccl = load_mdofs(str(nccl_dir / "cg-occ-n320-g*-*.json"))
    eff_copy = efficiency(cudacopy)
    eff_nccl = efficiency(nccl)

    for name, eff in (("CudaCopy", eff_copy), ("NCCL", eff_nccl)):
        for tag, _, _ in MODES:
            print(name, tag, [f"{e:.3f}" for e in eff[tag]])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=160, sharey=False)
    # CudaCopy falls off harder on this box; keep a lower floor so bars are not clipped.
    plot_panel(axes[0], eff_copy, "CudaCopy (peeraccess)", show_ylabel=True, ymin=0.25)
    plot_panel(axes[1], eff_nccl, "NCCL", show_ylabel=False, ymin=0.5)
    axes[1].legend(loc="upper right", frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
