#!/usr/bin/env python3
"""Fig.8-style efficiency: Carbon host scalars, Carbon device scalars, Neon PUT."""
from __future__ import annotations
import glob, json, sys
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
NEON_MODE = {"nOCC": "none", "sOCC": "standard", "eOCC": "extended", "e2OCC": "two_way_extended"}
GPUS = list(range(1, 9))

def load_carbon(pattern: str) -> dict[str, dict[int, float]]:
    data = {t: {} for t, *_ in MODES}
    for path in glob.glob(pattern):
        with open(path) as f:
            d = json.load(f)
        g = int(d["system"]["gpu_count"])
        ov = d["config"]["overlap"].replace("-", "_")
        if ov in data:
            data[ov][g] = float(d["results"]["mdofs"])
    return data

def load_neon_1d(neon_dir: Path, *, xfer: str = "get") -> dict[str, dict[int, float]]:
    """Load Neon dGrid 1d N=320 efficiencies. Paper Fig.8 bar uses GET (see PoissonPlotterRelative)."""
    data = {t: {} for t, *_ in MODES}
    cells = 320 ** 3
    for path in neon_dir.glob(f"dGrid_1d_320_*gpus_*OCC_{xfer}.json"):
        parts = path.name.replace(".json", "").split("_")
        g = int([p for p in parts if p.endswith("gpus")][0].replace("gpus", ""))
        mode_tok = [p for p in parts if p.endswith("OCC")][0]
        tag = NEON_MODE.get(mode_tok)
        if tag is None:
            continue
        d = json.loads(path.read_text())
        rec = d["RecordSet"][0]
        dyn = {a["name"]: a["mean"] for a in rec["DynamicAttribute"]}
        tts_ms = float(dyn["TimeToSolution"])
        it = float(dyn["IterationsTaken"])
        data[tag][g] = cells * it / (tts_ms / 1000.0) / 1e6
    return data

def eff(data, shared_base):
    out = {}
    for tag, *_ in MODES:
        out[tag] = [data[tag][g] / (g * shared_base) if g in data[tag] else float("nan") for g in GPUS]
    return out

def plot_panel(ax, effd, title, show_ylabel, ymin=0.25):
    x = np.arange(len(GPUS), dtype=float)
    n = len(MODES); width = 0.18
    offsets = (np.arange(n) - (n - 1) / 2.0) * width
    for i, (tag, label, color) in enumerate(MODES):
        ax.bar(x + offsets[i], effd[tag], width=width*0.95, color=color,
               edgecolor="#333", linewidth=0.6, label=label)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Number of GPUs")
    if show_ylabel: ax.set_ylabel("Efficiency")
    ax.set_xticks(x); ax.set_xticklabels([str(g) for g in GPUS])
    ax.set_ylim(ymin, 1.02)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#bbb")

def main():
    host_dir = Path(sys.argv[1]); device_dir = Path(sys.argv[2]); neon_dir = Path(sys.argv[3])
    out = sys.argv[4]
    host = load_carbon(str(host_dir / "cg-dense-occ-n320-g*-*.json"))
    device = load_carbon(str(device_dir / "cg-dense-occ-n320-g*-*.json"))
    neon = load_neon_1d(neon_dir, xfer="get")
    # shared baseline: prefer host none@1, else device none@1
    base_h = host["none"].get(1) or host["standard"].get(1)
    base_d = device["none"].get(1) or device["standard"].get(1)
    base_n = neon["none"].get(1) or neon["standard"].get(1)
    print("baselines host", base_h, "device", base_d, "neon", base_n)
    # Each panel uses its own none@1 as Fig.8 style for that series
    eh = eff(host, base_h); ed = eff(device, base_d); en = eff(neon, base_n)
    for name, e in (("host", eh), ("device", ed), ("neon", en)):
        for tag, *_ in MODES:
            vals = [f"{x:.3f}" if x==x else "nan" for x in e[tag]]
            print(name, tag, vals)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.8), dpi=160, sharey=True)
    plot_panel(axes[0], eh, "Carbon CudaCopy host scalars", True)
    plot_panel(axes[1], ed, "Carbon CudaCopy device scalars", False)
    plot_panel(axes[2], en, "Neon Fig.8 (GV100 GET, 1d)", False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
    # summary g8
    summary = {
        "baseline_host_none_g1": base_h,
        "baseline_device_none_g1": base_d,
        "baseline_neon_none_g1": base_n,
        "efficiency_g8": {
            "host": {t: eh[t][7] for t, *_ in MODES},
            "device": {t: ed[t][7] for t, *_ in MODES},
            "neon_gv100_get": {t: en[t][7] for t, *_ in MODES},
        },
        "mdofs_g8": {
            "host": {t: host[t].get(8) for t, *_ in MODES},
            "device": {t: device[t].get(8) for t, *_ in MODES},
            "neon_gv100_get": {t: neon[t].get(8) for t, *_ in MODES},
        },
    }
    sp = Path(out).with_suffix(".json")
    sp.write_text(json.dumps(summary, indent=2))
    print("wrote", sp)

if __name__ == "__main__":
    main()
