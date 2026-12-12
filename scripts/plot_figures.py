#!/usr/bin/env python3
"""Regenerate summary mechanism & plug-in comparison figures from curated JSONs.

Usage:
    python3 scripts/plot_figures.py --out-dir runs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def plot_mechanism_summary(out_dir: Path) -> None:
    d = json.loads((ROOT / "results" / "ablation_and_sensitivity.json").read_text())
    pools = json.loads((ROOT / "results" / "plugin_external_pools.json").read_text())

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)

    # Panel A: Plug-in gain across the 4 external pools
    pool_order = ["Ext5_NoAxon", "Ext4_Mixed", "Ext3_DeepOnly", "Ext6_All"]
    labels = ["Ext5\n(No-Axon)", "Ext4\n(Mixed)", "Ext3\n(Deep-Only)", "Ext6\n(All)"]
    x = np.arange(len(pool_order))
    w = 0.24
    v_rank = [pools[k]["means_VUS_PR"]["RankNorm"] for k in pool_order]
    v_nb = [pools[k]["means_VUS_PR"]["NaiveBody_k1"] for k in pool_order]
    v_pot = [pools[k]["means_VUS_PR"]["PurePrefixPOT"] for k in pool_order]

    axes[0].bar(x - w, v_rank, w, label="RankNorm", color="#94a3b8")
    axes[0].bar(x, v_nb, w, label="Naive-Body", color="#60a5fa")
    axes[0].bar(x + w, v_pot, w, label="TP-POT (Causal)", color="#1d4ed8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("VUS-PR (TSB-AD-M-Eva, 180 series)")
    axes[0].set_title("(a) Plug-In Calibration Across External Pools")
    axes[0].set_ylim(0.32, 0.54)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Prefix contamination curve
    contam = d.get("synthetic_prefix_contamination", [])
    if isinstance(contam, list) and contam:
        xs = [float(r["contam_pct"]) for r in contam]
        for key, label, color in [
            ("POT_q995", "TP-POT (q_hi=99.5%)", "#1d4ed8"),
            ("POT_q990", "TP-POT (q_hi=99.0%)", "#0ea5e9"),
            ("ParamGPD", "Parametric GPD", "#dc2626"),
            ("NaiveBody", "Naive-Body", "#64748b"),
        ]:
            ys = [float(r[key]) for r in contam if key in r]
            if len(ys) == len(xs):
                axes[1].plot(xs, ys, marker="o", linewidth=2, label=label, color=color)
        axes[1].set_xlabel("Prefix Anomaly Contamination (%)")
        axes[1].set_ylabel("VUS-PR")
        axes[1].set_title("(b) Prefix Contamination Robustness")
        axes[1].legend(frameon=False, fontsize=8)
        axes[1].grid(True, linestyle="--", alpha=0.35)
    else:
        axes[1].text(0.5, 0.5, "Contamination trace unavailable", ha="center", va="center")

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "summary_reproduced.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate summary figures from results/ JSONs.")
    parser.add_argument("--out-dir", default="runs/figures")
    args = parser.parse_args()
    plot_mechanism_summary(Path(args.out_dir))


if __name__ == "__main__":
    main()
