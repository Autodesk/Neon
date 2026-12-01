#!/usr/bin/env python3
"""Fig.8-style efficiency: Carbon CUDA + HIP-on-NVIDIA fused panels + Neon."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
if Path("/plotlib").is_dir():
    sys.path.insert(0, "/plotlib")
from plot_host_device_neon import MODES, eff, load_carbon, load_neon_1d, plot_panel  # noqa: E402


def main() -> None:
    sweep = Path(sys.argv[1])
    neon_dir = Path(sys.argv[2])
    neon_label = sys.argv[3]
    out = Path(sys.argv[4])

    keys = (
        "host_node",
        "host_graph",
        "device_node",
        "device_graph",
        "device_graph_fused",
        "device_graph_fused_cuda",
        "hip_device_graph_fused",
        "hip_device_graph_fused_cuda",
    )
    series = {k: load_carbon(str(sweep / k / "cg-dense-occ-n320-g*-*.json")) for k in keys}
    neon = load_neon_1d(neon_dir, xfer="get")

    base_h = series["host_node"]["none"][1]
    base_d = series["device_node"]["none"][1]
    # HIP panels use the HIP fused no-OCC 1-GPU point as the efficiency baseline.
    base_hip = series["hip_device_graph_fused"]["none"][1]
    effs = {
        "host_node": eff(series["host_node"], base_h),
        "host_graph": eff(series["host_graph"], base_h),
        "device_node": eff(series["device_node"], base_d),
        "device_graph": eff(series["device_graph"], base_d),
        "device_graph_fused": eff(series["device_graph_fused"], base_d),
        "device_graph_fused_cuda": eff(series["device_graph_fused_cuda"], base_d),
        "hip_device_graph_fused": eff(series["hip_device_graph_fused"], base_hip),
        "hip_device_graph_fused_cuda": eff(series["hip_device_graph_fused_cuda"], base_hip),
    }
    eff_neon = eff(neon, neon["none"].get(1) or neon["standard"][1])

    fig, axes = plt.subplots(3, 4, figsize=(19.5, 10.6), dpi=160, sharey=True)
    plot_panel(axes[0][0], effs["host_node"], "Carbon host scalars, node-level", True)
    plot_panel(axes[0][1], effs["host_graph"], "Carbon host scalars, graph-level", False)
    plot_panel(axes[0][2], eff_neon, f"Neon ({neon_label} GET, 1d)", False)
    axes[0][3].axis("off")

    plot_panel(axes[1][0], effs["device_node"], "Carbon device scalars, node-level", True)
    plot_panel(axes[1][1], effs["device_graph"], "Carbon device scalars, graph-level", False)
    plot_panel(axes[1][2], effs["device_graph_fused"], "CUDA device+fused-dots, graph-level", False)
    plot_panel(
        axes[1][3],
        effs["device_graph_fused_cuda"],
        "CUDA device+fused-dots+cuda-graph",
        False,
    )

    axes[2][0].axis("off")
    axes[2][1].axis("off")
    plot_panel(
        axes[2][2],
        effs["hip_device_graph_fused"],
        "HIP-on-NVIDIA device+fused-dots, graph-level",
        True,
    )
    plot_panel(
        axes[2][3],
        effs["hip_device_graph_fused_cuda"],
        "HIP-on-NVIDIA device+fused-dots+cuda-graph",
        False,
    )

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)

    summary = {
        "efficiency_g8": {k: {t: e[t][7] for t, *_ in MODES} for k, e in effs.items()},
        "mdofs_g8": {k: {t: d[t].get(8) for t, *_ in MODES} for k, d in series.items()},
        "neon_efficiency_g8": {t: eff_neon[t][7] for t, *_ in MODES},
        "neon_mdofs_g8": {t: neon[t].get(8) for t, *_ in MODES},
        "baselines": {
            "host_node_none_g1": base_h,
            "device_node_none_g1": base_d,
            "hip_device_graph_fused_none_g1": base_hip,
        },
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    for key, e in summary["efficiency_g8"].items():
        print(key, {t: round(v, 3) if v == v else None for t, v in e.items()})
    print("neon", {t: round(v, 3) for t, v in summary["neon_efficiency_g8"].items()})


if __name__ == "__main__":
    main()
