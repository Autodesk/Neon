#!/usr/bin/env python3
"""Fig.8-style efficiency: Carbon node vs graph executor (host and device scalars) next to Neon."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_host_device_neon import MODES, eff, load_carbon, load_neon_1d, plot_panel  # noqa: E402


def main() -> None:
    sweep = Path(sys.argv[1])
    neon_dir = Path(sys.argv[2])
    neon_label = sys.argv[3]
    out = Path(sys.argv[4])

    series = {}
    for sc in ("host", "device"):
        for ex in ("node", "graph"):
            series[(sc, ex)] = load_carbon(str(sweep / f"{sc}_{ex}" / "cg-dense-occ-n320-g*-*.json"))
    neon = load_neon_1d(neon_dir, xfer="get")

    # Baseline per scalar mode: node-level No OCC on 1 GPU (both executors are identical there).
    effs = {}
    for (sc, ex), data in series.items():
        effs[(sc, ex)] = eff(data, series[(sc, "node")]["none"][1])
    eff_neon = eff(neon, neon["none"].get(1) or neon["standard"][1])

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.4), dpi=160, sharey=True)
    titles = {"node": "node-level executor", "graph": "graph-level executor"}
    for row, sc in enumerate(("host", "device")):
        for col, ex in enumerate(("node", "graph")):
            plot_panel(axes[row][col], effs[(sc, ex)], f"Carbon {sc} scalars, {titles[ex]}", col == 0)
    plot_panel(axes[0][2], eff_neon, f"Neon ({neon_label} GET, 1d)", False)
    axes[1][2].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)

    summary = {
        "efficiency_g8": {f"{sc}_{ex}": {t: e[t][7] for t, *_ in MODES} for (sc, ex), e in effs.items()},
        "mdofs_g8": {f"{sc}_{ex}": {t: d[t].get(8) for t, *_ in MODES} for (sc, ex), d in series.items()},
        "neon_efficiency_g8": {t: eff_neon[t][7] for t, *_ in MODES},
        "neon_mdofs_g8": {t: neon[t].get(8) for t, *_ in MODES},
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    for key, e in summary["efficiency_g8"].items():
        print(key, {t: round(v, 3) for t, v in e.items()})
    print("neon", {t: round(v, 3) for t, v in summary["neon_efficiency_g8"].items()})


if __name__ == "__main__":
    main()
