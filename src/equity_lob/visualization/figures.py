"""README research figures rendered from the exported files in reports/data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equity_lob.config import BLOCK_NS, OPEN_NS, path
from equity_lob.modeling.metrics import PAIRS, paired_deltas
from equity_lob.storage import read_json
from equity_lob.visualization.theme import COLORS, apply_theme

FULL_MODEL = "lightgbm_full_required__none"
STATIC_FLOW, STATIC = PAIRS["static_flow_vs_static_lgbm"]
BENCHMARK = {
    "train_prior__none": ("Training prior", "gray"),
    "logistic_imbalance_only__none": ("Logistic · imbalance", "gray"),
    "logistic_static_book__none": ("Logistic · book", "gray"),
    "logistic_message_flow__none": ("Logistic · flow", "gray"),
    "logistic_full_required__none": ("Logistic · full", "gray"),
    "lightgbm_static_book__none": ("LightGBM · book", "blue"),
    "lightgbm_message_flow__none": ("LightGBM · flow", "blue"),
    "lightgbm_static_plus_message_flow__none": ("LightGBM · book + flow", "teal"),
    FULL_MODEL: ("LightGBM · full", "positive"),
}
ABLATIONS = {
    "Book order-flow imbalance": ("lightgbm_full_minus_book_ofi__none", "teal"),
    "Event timing": ("lightgbm_full_minus_timing__none", "blue"),
    "Liquidity dynamics": ("lightgbm_full_minus_liquidity_dynamics__none", "orange"),
    "Order lifecycle": ("lightgbm_full_minus_lifecycle__none", "gray"),
}


def _save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight", metadata={"Software": None})
    svg = output / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None, "Creator": None})
    # Matplotlib emits trailing spaces in multiline path coordinates.
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
    plt.close(fig)


def _title(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", weight="bold", color=COLORS["navy"], pad=28)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9, color=COLORS["gray"])


def _lollipop(ax: plt.Axes, values: pd.Series, color: str, fmt: str) -> None:
    y = np.arange(len(values))
    ax.hlines(y, 0, values.values, color="#C9D6E2", lw=2)
    ax.scatter(values.values, y, s=75, color=color, zorder=3)
    ax.set_yticks(y, values.index)
    ax.margins(x=0.14, y=0.08)
    for yi, v in zip(y, values.values):
        ax.annotate(
            format(v, fmt),
            (v, yi),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )


def data_scale(summary: dict, output: Path) -> None:
    dates = [d["date"] for d in summary["days"]]
    rows = [d["l2_rows"] / 1e6 for d in summary["days"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = [COLORS["blue"], COLORS["teal"], COLORS["navy"]]
    bars = ax.bar(dates, rows, color=[palette[i % 3] for i in range(len(dates))])
    ax.bar_label(bars, labels=[f"{x:.1f}M" for x in rows], padding=3)
    ax.set_ylim(0, max(rows) * 1.12)
    ax.set_ylabel("Top-10 L2 states (millions)")
    ax.tick_params(axis="x", rotation=25)
    subtitle = f"{summary['l2_rows'] / 1e6:.1f}M states from {summary['messages'] / 1e9:.2f}B ITCH messages across the full exchange"
    _title(ax, f"Deterministic full-day reconstructions across {len(dates)} trading days", subtitle)
    _save(fig, output, "data_scale")


def flow_increment(blocks: pd.DataFrame, symbols: list[str], output: Path) -> None:
    delta = paired_deltas(blocks[blocks.model == STATIC_FLOW], blocks[blocks.model == STATIC])
    if delta.index.get_level_values("date").nunique() != 1:
        raise ValueError("the intraday heatmap requires one trading date")
    heat = delta.droplevel("date").unstack("block").reindex(symbols)
    by_stock = heat.mean(axis=1).sort_values()
    heat = heat.loc[by_stock.index[::-1]]
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=9.5)
    # Keep zero visible on either scale, including reruns with negative deltas.
    span = max(abs(delta).max(), 1e-8)
    negative = delta.min() < 0
    image = ax.imshow(
        heat.to_numpy(),
        aspect="auto",
        cmap="RdBu" if negative else "YlGnBu",
        vmin=-span if negative else 0,
        vmax=span,
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(heat)), heat.index)
    minute = (OPEN_NS + heat.columns.to_numpy() * BLOCK_NS) // 60_000_000_000
    ax.set_xticks(np.arange(len(minute)), [f"{t // 60:02d}:{t % 60:02d}" for t in minute])
    ax.set_xlabel("Start of interval (New York time)", labelpad=9)
    ax.set_xticks(np.arange(0.5, len(heat.columns) - 0.5), minor=True)
    ax.set_yticks(np.arange(0.5, len(heat.index) - 0.5), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=1.3, alpha=0.85)
    for i, symbol in enumerate(heat.index):
        ax.text(1.018, i, f"{by_stock[symbol]:.4f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9.5)
    ax.text(1.018, 1.02, "Mean", transform=ax.transAxes, fontsize=9, weight="bold", color=COLORS["navy"])
    fig.colorbar(image, ax=ax, pad=0.10, fraction=0.04).set_label("Log loss difference", labelpad=8)
    _title(
        ax,
        "Change in log loss when adding order flow to the book",
        f"Temperature-scaled LightGBM  ·  static − (static + flow)  ·  {int((delta > 0).sum())} of {len(delta)} cells above zero",
    )
    _save(fig, output, "message_flow_heatmap")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    _lollipop(ax, by_stock, COLORS["teal"], ".4f")
    ax.axvline(float(delta.mean()), color=COLORS["navy"], ls="--", lw=1.5, label=f"Overall mean {delta.mean():.4f}")
    ax.set_xlabel("Mean incremental predictive value · Δ log loss")
    ax.legend(frameon=False, loc="lower right")
    _title(
        ax,
        "Mean change in log loss by equity",
        "Temperature-scaled LightGBM  ·  positive values favor the model with order flow",
    )
    _save(fig, output, "per_stock_flow_gain")


def model_benchmark(metrics: pd.DataFrame, output: Path) -> None:
    selected = metrics.loc[list(BENCHMARK)]
    labels = [label for label, _ in BENCHMARK.values()]
    colors = [COLORS[color] for _, color in BENCHMARK.values()]
    y = np.arange(len(selected))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.6), sharey=True)
    fig.subplots_adjust(wspace=0.18, top=0.79, left=0.23, right=0.98)
    for ax, metric, title in zip(axes, ["directional_auc", "log_loss"], ["Directional AUC  ↑", "Log loss  ↓"]):
        values = selected[metric].to_numpy()
        baseline = values[0]
        ax.grid(axis="y", visible=False)
        ax.axvline(baseline, ls="--", color=COLORS["gray"], lw=1.1)
        ax.hlines(y, baseline, values, color=colors, lw=2.5, alpha=0.55)
        ax.scatter(values, y, color=colors, s=55, zorder=3)
        ax.set_yticks(y, labels)
        ax.tick_params(length=0, pad=7)
        ax.set_ylim(len(y) - 0.5, -0.5)
        span = max(float(np.ptp(values)), 0.05)
        ax.set_xlim(values.min() - span * (0.27 if values.min() < baseline else 0.08), values.max() + span * 0.27)
        for yi, v in zip(y, values):
            offset = -8 if v < baseline else 8
            ax.annotate(
                f"{v:.4f}",
                (v, yi),
                xytext=(offset, 0),
                textcoords="offset points",
                ha="right" if offset < 0 else "left",
                va="center",
                fontsize=9,
            )
        ax.set_title(title, loc="left", fontsize=11, color=COLORS["navy"], weight="bold", pad=10)
    fig.text(0.23, 0.95, "Midprice direction over 100 ms", weight="bold", color=COLORS["navy"], fontsize=15)
    fig.text(0.23, 0.90, "Raw model probabilities  ·  dashed lines mark the training class prior", color=COLORS["gray"])
    _save(fig, output, "model_benchmark")


def signal_deciles(model: dict, output: Path) -> None:
    if model["decile_means"] is None:
        fig, ax = plt.subplots(figsize=(9.5, 2))
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Score deciles unavailable for a constant score or fewer than ten observations.", ha="center")
        _save(fig, output, "signal_deciles")
        return
    deciles = np.asarray(model["decile_means"], float)
    x = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.axhline(0, color=COLORS["gray"], lw=1)
    ax.plot(x, deciles, color=COLORS["teal"], lw=2.5, marker="o", ms=7)
    ax.fill_between(x, 0, deciles, where=deciles >= 0, color=COLORS["positive"], alpha=0.12)
    ax.fill_between(x, 0, deciles, where=deciles < 0, color=COLORS["blue"], alpha=0.10)
    ax.set_xticks(x)
    ax.set_xlabel("Decile of P(up) − P(down)", labelpad=7)
    ax.set_ylabel("Mean midprice change (spreads)")
    ic = f"{model['spearman_ic']:.3f}" if model["spearman_ic"] is not None else "undefined"
    subtitle = f"Spearman IC {ic}  ·  top minus bottom decile {model['top_minus_bottom']:.3f} spreads"
    _title(ax, "Midprice change over 100 ms by score decile", subtitle)
    _save(fig, output, "signal_deciles")


def per_stock_mcc(per_stock: dict, output: Path) -> None:
    mcc = pd.Series({symbol: values["mcc"] for symbol, values in per_stock.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    _lollipop(ax, mcc, COLORS["positive"], ".3f")
    ax.axvline(0, color=COLORS["gray"], lw=1)
    ax.set_xlabel("Matthews correlation coefficient")
    _title(ax, "Matthews correlation by equity", "Full LightGBM  ·  100 ms direction on the development day")
    _save(fig, output, "per_stock_mcc")


def ablation(metrics: pd.DataFrame, output: Path) -> None:
    full = float(metrics.loc[FULL_MODEL, "log_loss"])
    values = {label: float(metrics.loc[key, "log_loss"]) - full for label, (key, _) in ABLATIONS.items()}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(list(values), list(values.values()), color=[COLORS[c] for _, c in ABLATIONS.values()])
    ax.axvline(0, color=COLORS["gray"], lw=1)
    ax.bar_label(bars, labels=[f"{v:+.5f}" for v in values.values()], padding=4)
    ax.margins(x=0.18)
    ax.set_xlabel("Log loss after removal − full model log loss", labelpad=8)
    _title(
        ax,
        "Change in log loss by omitted feature group",
        f"Full LightGBM log loss {full:.5f}  ·  positive values indicate higher loss after removal",
    )
    _save(fig, output, "ablation")


def build(data: Path | None = None, output: Path | None = None) -> list[str]:
    data = data or path("reports") / "data"
    output = output or path("reports") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    summary = read_json(data / "dataset_summary.json")
    results = read_json(data / "development_results.json")
    metrics = pd.read_parquet(data / "candidate_metrics.parquet").set_index("model_view")
    blocks = pd.read_parquet(data / "block_metrics.parquet")
    apply_theme()
    data_scale(summary, output)
    flow_increment(blocks, summary["symbols"], output)
    model_benchmark(metrics, output)
    signal_deciles(results["metrics"][FULL_MODEL], output)
    per_stock_mcc(results["per_stock"][FULL_MODEL], output)
    ablation(metrics, output)
    return sorted(p.stem for p in output.glob("*.svg"))
