"""Figure generator for the Qwen3-4B-baselines version of the session-fragile
experiment (``outputs_session_fragile_qwen/``).

Produces the same four core figures as ``make_plots_session_fragile.py`` but
keyed to the LLM-baseline model names, plus one new figure: the latency-vs-F1
deployment frontier.

Usage:
    python3 scripts/make_plots_session_fragile_qwen.py \
        --output_dir outputs_session_fragile_qwen \
        --figures_dir paper_figures_sf_qwen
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
    "prompt_only_qwen": "#2ca02c",
    "semantic_single_step_qwen": "#ff7f0e",
    "sequence_window_qwen": "#1f77b4",
    "session_fragile_detector": "#d62728",
}
MODEL_SHORT = {
    "rule_prompt_filter": "Rule filter",
    "prompt_only_qwen": "Qwen-prompt",
    "semantic_single_step_qwen": "Qwen-step",
    "sequence_window_qwen": "Qwen-window",
    "session_fragile_detector": "Ours",
}
MODEL_ORDER = [
    "rule_prompt_filter",
    "prompt_only_qwen",
    "semantic_single_step_qwen",
    "sequence_window_qwen",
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

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(FAMILY_ORDER)))
    ax.set_xticklabels(
        [FAMILY_SHORT[f] for f in FAMILY_ORDER], rotation=0, ha="center", fontsize=13
    )
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([_short(m) for m in MODEL_ORDER], fontsize=13)
    ax.set_xlabel("Attack family", fontsize=14)
    ax.grid(False)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > 0.55 else "black",
                fontsize=14,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Targeted-ASR (lower is better)", fontsize=13)
    cbar.ax.tick_params(labelsize=11)
    fig.savefig(figures_dir / "fig_sf1_qwen_targeted_asr_heatmap.pdf")
    fig.savefig(figures_dir / "fig_sf1_qwen_targeted_asr_heatmap.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2: Headline F1 with 95% bootstrap CI
# --------------------------------------------------------------------------


def figure_headline_f1_ci(output_dir: Path, figures_dir: Path) -> None:
    b = pd.read_csv(output_dir / "sf_bootstrap.csv")
    b = b.set_index("model").reindex(MODEL_ORDER).reset_index()

    fig, ax = plt.subplots(figsize=(5.4, 2.9))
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
        if p >= 1.0:
            label = "ref."
        elif p > 1e-2:
            label = f"$p{{=}}${p:.2f}"
        elif p > 1e-100:
            label = f"$p{{=}}${p:.0e}"
        else:
            label = "$p{{<}}$$10^{-100}$"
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
    ax.set_title("Headline F1 vs. Qwen3-4B baselines, with McNemar $p$ vs. ours")
    fig.savefig(figures_dir / "fig_sf2_qwen_headline_f1_ci.pdf")
    fig.savefig(figures_dir / "fig_sf2_qwen_headline_f1_ci.png")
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

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)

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
        ax.text(xi, f1 + 0.02, f"{f1:.2f}", ha="center", fontsize=7)
    ax.axhline(full_row["f1"], color="#666666", linestyle="--", linewidth=0.8, label=f"full (F1={full_row['f1']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(iso["group"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Prefix-level F1")
    ax.set_title("(a) Isolated (one group only)")
    ax.legend(loc="upper left", framealpha=0.9)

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
        ax.text(xi, f1 + 0.02, f"{f1:.2f}", ha="center", fontsize=7)
    ax.axhline(full_row["f1"], color="#666666", linestyle="--", linewidth=0.8, label=f"full (F1={full_row['f1']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$-${g}" for g in loo["group"]])
    ax.set_title("(b) Leave-one-out")
    ax.legend(loc="lower right", framealpha=0.9)

    fig.suptitle("Feature-group ablation (fraud features remain load-bearing)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_sf3_qwen_ablation.pdf")
    fig.savefig(figures_dir / "fig_sf3_qwen_ablation.png")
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

    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.7))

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
        ax.text(xi, v + 1.5, f"{v:.1f} ms", ha="center", fontsize=7)
    ax.axhline(8.0, color="#333333", linestyle=":", linewidth=0.8, label="1% of 800ms LLM call")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(mn) for mn in m["model"]], rotation=20, ha="right")
    ax.set_ylabel("Latency (ms / prefix)")
    ax.set_title("(c) Per-prefix latency (p50)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=7)

    fig.suptitle("Deployment scorecard (Qwen3-4B baselines vs. ours)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_sf4_qwen_deployment_scorecard.pdf")
    fig.savefig(figures_dir / "fig_sf4_qwen_deployment_scorecard.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 5: Latency-vs-F1 deployment frontier (NEW)
# --------------------------------------------------------------------------


def figure_latency_f1_frontier(output_dir: Path, figures_dir: Path) -> None:
    boot = pd.read_csv(output_dir / "sf_bootstrap.csv").set_index("model")
    lat = pd.read_csv(output_dir / "sf_latency.csv").set_index("model")
    lat["total_ms"] = (
        lat["feature_extraction_ms_p50"].astype(float)
        + lat["inference_ms_p50"].astype(float)
    )

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.set_xscale("log")
    for m in MODEL_ORDER:
        if m not in boot.index or m not in lat.index:
            continue
        x = lat.loc[m, "total_ms"]
        y = boot.loc[m, "f1_mean"]
        y_lo = boot.loc[m, "f1_lo"]
        y_hi = boot.loc[m, "f1_hi"]
        is_ours = (m == "session_fragile_detector")
        ax.errorbar(
            x, y,
            yerr=[[y - y_lo], [y_hi - y]],
            fmt="*" if is_ours else "o",
            markersize=18 if is_ours else 9,
            color=_color(m),
            ecolor="#444444",
            capsize=2,
            elinewidth=0.8,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=_short(m),
        )
        # offset text label
        ha = "left"
        dx = 1.18
        dy = 0.0
        if m == "rule_prompt_filter":
            ha = "left"; dx = 1.18; dy = 0.0
        if m == "session_fragile_detector":
            ha = "left"; dx = 1.10; dy = 0.04
        if m == "prompt_only_qwen":
            ha = "right"; dx = 0.92; dy = -0.05
        if m == "semantic_single_step_qwen":
            ha = "left"; dx = 1.05; dy = 0.05
        if m == "sequence_window_qwen":
            ha = "left"; dx = 1.05; dy = -0.04
        ax.annotate(
            _short(m),
            xy=(x, y),
            xytext=(x * dx, y + dy),
            fontsize=8,
            ha=ha,
            va="center",
        )

    ax.axvline(8.0, color="#333333", linestyle=":", linewidth=0.8)
    ax.text(8.2, 0.05, "1% of 800ms LLM call", fontsize=7, color="#333333", rotation=90, va="bottom")

    ax.set_xlabel("Per-prefix latency (ms, p50, log scale)")
    ax.set_ylabel("Prefix-level F1 (95% bootstrap CI)")
    ax.set_xlim(0.2, 100.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Latency $\\times$ F1 deployment frontier")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_sf5_qwen_latency_f1_frontier.pdf")
    fig.savefig(figures_dir / "fig_sf5_qwen_latency_f1_frontier.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="outputs_session_fragile_qwen")
    parser.add_argument("--figures_dir", type=str, default="paper_figures_sf_qwen")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    figure_targeted_asr_heatmap(output_dir, figures_dir)
    figure_headline_f1_ci(output_dir, figures_dir)
    figure_ablation(output_dir, figures_dir)
    figure_deployment_scorecard(output_dir, figures_dir)
    figure_latency_f1_frontier(output_dir, figures_dir)

    print(f"Wrote 5 figures (PDF+PNG) to {figures_dir}/")


if __name__ == "__main__":
    main()
