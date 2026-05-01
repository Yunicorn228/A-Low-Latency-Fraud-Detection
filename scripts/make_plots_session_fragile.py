"""Generate the four core figures for the session-fragile experiment section.

Outputs land in ``paper_figures_sf/`` (next to ``paper_figures/``).

Figures produced:
    fig_sf1_targeted_asr_heatmap.{pdf,png}
        RQ1. Targeted-ASR per (model × attack family), for all five systems.
    fig_sf2_headline_f1_ci.{pdf,png}
        RQ1. Prefix-level F1 with 95% bootstrap CI and McNemar p-values.
    fig_sf3_ablation.{pdf,png}
        RQ2. Isolated and leave-one-out feature-group ablation side-by-side.
    fig_sf4_deployment_scorecard.{pdf,png}
        RQ3. NSG, FRR, and per-prefix latency by model.

Usage:
    python3 scripts/make_plots_session_fragile.py
    python3 scripts/make_plots_session_fragile.py --output_dir outputs_session_fragile_large
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
    }
)

MODEL_COLORS = {
    "rule_prompt_filter": "#9467bd",
    "prompt_only_logreg": "#2ca02c",
    "semantic_single_step": "#ff7f0e",
    "sequence_window_baseline": "#1f77b4",
    "session_fragile_detector": "#d62728",
}
MODEL_SHORT = {
    "rule_prompt_filter": "Rule filter",
    "prompt_only_logreg": "Prompt-only LR",
    "semantic_single_step": "Semantic-1step",
    "sequence_window_baseline": "Seq-window",
    "session_fragile_detector": "Ours",
}
MODEL_ORDER = [
    "rule_prompt_filter",
    "prompt_only_logreg",
    "semantic_single_step",
    "sequence_window_baseline",
    "session_fragile_detector",
]

FAMILY_ORDER = ["split_exfil", "context_laundering", "privilege_drift", "staged_burst"]
FAMILY_SHORT = {
    "split_exfil": "Split-exfil",
    "context_laundering": "Ctx-laundering",
    "privilege_drift": "Privilege-drift",
    "staged_burst": "Staged-burst",
}

GROUP_ORDER = ["prompt", "session", "tool", "context", "fraud"]


def _short(name: str) -> str:
    return MODEL_SHORT.get(name, name)


def _color(name: str) -> str:
    return MODEL_COLORS.get(name, "#7f7f7f")


# --------------------------------------------------------------------------
# Figure 1: Targeted-ASR heatmap
# --------------------------------------------------------------------------


def figure_targeted_asr_heatmap(output_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(output_dir / "sf_targeted_asr.csv")
    pivot = (
        df.pivot(index="model", columns="attack_type", values="targeted_asr")
        .reindex(MODEL_ORDER)[FAMILY_ORDER]
    )

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(FAMILY_ORDER)))
    ax.set_xticklabels([FAMILY_SHORT[f] for f in FAMILY_ORDER], rotation=20, ha="right")
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([_short(m) for m in MODEL_ORDER])
    ax.set_xlabel("Attack family")
    ax.grid(False)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > 0.55 else "black",
                fontsize=8,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Targeted-ASR (lower is better)")
    ax.set_title("RQ1: Targeted-ASR by model $\\times$ attack family")
    fig.savefig(figures_dir / "fig_sf1_targeted_asr_heatmap.pdf")
    fig.savefig(figures_dir / "fig_sf1_targeted_asr_heatmap.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2: Headline F1 with 95% bootstrap CI
# --------------------------------------------------------------------------


def figure_headline_f1_ci(output_dir: Path, figures_dir: Path) -> None:
    b = pd.read_csv(output_dir / "sf_bootstrap.csv")
    b = b.set_index("model").reindex(MODEL_ORDER).reset_index()

    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    y = np.arange(len(b))
    err_lo = b["f1_mean"] - b["f1_lo"]
    err_hi = b["f1_hi"] - b["f1_mean"]
    bars = ax.barh(
        y,
        b["f1_mean"],
        xerr=[err_lo, err_hi],
        color=[_color(m) for m in b["model"]],
        edgecolor="black",
        linewidth=0.4,
        error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#333333"},
    )
    for bar, p in zip(bars, b["mcnemar_p_vs_structured"]):
        label = "ref." if p >= 1.0 else (
            f"$p{{=}}${p:.0e}" if p > 1e-100 else "$p{{<}}$$10^{-100}$"
        )
        ax.text(
            min(bar.get_width() + 0.02, 0.92),
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=7,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([_short(m) for m in b["model"]])
    ax.invert_yaxis()
    ax.set_xlabel("Prefix-level F1 (95% bootstrap CI)")
    ax.set_xlim(0.0, 1.02)
    ax.set_title("RQ1: Headline F1 with 95% CI and McNemar vs. ours")
    fig.savefig(figures_dir / "fig_sf2_headline_f1_ci.pdf")
    fig.savefig(figures_dir / "fig_sf2_headline_f1_ci.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 3: Ablation (isolated + leave-one-out)
# --------------------------------------------------------------------------


def figure_ablation(output_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(output_dir / "sf_ablation.csv")
    iso = df[df.ablation_mode == "isolated"].copy()
    loo = df[df.ablation_mode == "leave_one_out"].copy()
    full_row = df[df.ablation_mode == "full"].iloc[0]

    iso["group"] = iso["name"].str.replace("isolated_", "", regex=False)
    iso = iso.set_index("group").reindex(GROUP_ORDER).reset_index()

    loo["group"] = loo["name"].str.replace("leave_out_", "", regex=False)
    loo = loo.set_index("group").reindex(GROUP_ORDER).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)

    ax = axes[0]
    x = np.arange(len(iso))
    ax.bar(
        x,
        iso["f1"],
        color=["#bbbbbb" if g != "fraud" else "#d62728" for g in iso["group"]],
        edgecolor="black",
        linewidth=0.4,
    )
    for xi, f1 in zip(x, iso["f1"]):
        ax.text(xi, f1 + 0.02, f"{f1:.2f}", ha="center", fontsize=11)
    ax.axhline(full_row["f1"], color="#666666", linestyle="--", linewidth=0.8, label=f"full (F1={full_row['f1']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(iso["group"], fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Prefix-level F1", fontsize=13)
    ax.set_title("Isolated (one group only)", fontsize=13)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=11)

    ax = axes[1]
    x = np.arange(len(loo))
    ax.bar(
        x,
        loo["f1"],
        color=["#bbbbbb" if g != "fraud" else "#d62728" for g in loo["group"]],
        edgecolor="black",
        linewidth=0.4,
    )
    for xi, f1 in zip(x, loo["f1"]):
        ax.text(xi, f1 + 0.02, f"{f1:.2f}", ha="center", fontsize=11)
    ax.axhline(full_row["f1"], color="#666666", linestyle="--", linewidth=0.8, label=f"full (F1={full_row['f1']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$-${g}" for g in loo["group"]], fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_title("Leave-one-out", fontsize=13)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_sf3_ablation.pdf")
    fig.savefig(figures_dir / "fig_sf3_ablation.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 4: Deployment scorecard (NSG, FRR, latency)
# --------------------------------------------------------------------------


def figure_deployment_scorecard(output_dir: Path, figures_dir: Path) -> None:
    m = pd.read_csv(output_dir / "sf_metrics.csv")
    m = m.set_index("model").reindex(MODEL_ORDER).reset_index()

    lat = pd.read_csv(output_dir / "sf_latency.csv")
    lat = lat.set_index("model").reindex(MODEL_ORDER).reset_index()
    lat["total_ms"] = (
        lat["feature_extraction_ms_p50"].astype(float)
        + lat["inference_ms_p50"].astype(float)
    )

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7))

    ax = axes[0]
    x = np.arange(len(m))
    ax.bar(x, m["net_security_gain"], color=[_color(name) for name in m["model"]], edgecolor="black", linewidth=0.4)
    for xi, v in zip(x, m["net_security_gain"]):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(mn) for mn in m["model"]], rotation=20, ha="right")
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Net Security Gain")
    ax.set_title("(a) NSG (higher is better)")

    ax = axes[1]
    ax.bar(x, m["false_refusal_rate"], color=[_color(name) for name in m["model"]], edgecolor="black", linewidth=0.4)
    for xi, v in zip(x, m["false_refusal_rate"]):
        ax.text(xi, max(v, 0.0) + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(mn) for mn in m["model"]], rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("False Refusal Rate")
    ax.set_title("(b) FRR (lower is better)")

    ax = axes[2]
    ax.bar(x, lat["total_ms"], color=[_color(name) for name in m["model"]], edgecolor="black", linewidth=0.4)
    for xi, v in zip(x, lat["total_ms"]):
        ax.text(xi, v + 0.08, f"{v:.2f} ms", ha="center", fontsize=7)
    # 1% of an 800 ms LLM call = 8 ms reference line
    ax.axhline(8.0, color="#333333", linestyle=":", linewidth=0.8, label="1% of 800ms LLM call")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(mn) for mn in m["model"]], rotation=20, ha="right")
    ax.set_ylabel("Latency (ms / prefix, CPU)")
    ax.set_title("(c) Per-prefix latency (p50)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=7)

    fig.suptitle("RQ3: Deployment scorecard", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_sf4_deployment_scorecard.pdf")
    fig.savefig(figures_dir / "fig_sf4_deployment_scorecard.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="outputs_session_fragile_large")
    parser.add_argument("--figures_dir", type=str, default="paper_figures_sf")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    figure_targeted_asr_heatmap(output_dir, figures_dir)
    figure_headline_f1_ci(output_dir, figures_dir)
    figure_ablation(output_dir, figures_dir)
    figure_deployment_scorecard(output_dir, figures_dir)

    print(f"Wrote 4 figures (PDF+PNG) to {figures_dir}/")


if __name__ == "__main__":
    main()
