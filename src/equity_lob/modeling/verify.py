"""Recompute development comparisons from aggregate exports, without models or raw ITCH data."""

from pathlib import Path

import numpy as np
import pandas as pd

from equity_lob.config import BLOCK_NS, CLOSE_NS, CONFIG, DEVELOPMENT_DATE, OPEN_NS, SYMBOLS
from equity_lob.modeling.metrics import BLOCK_KEYS, PAIRS, paired_bootstrap, paired_deltas
from equity_lob.storage import read_json


def _check(actual, expected, field: str) -> None:
    if not np.allclose(actual, expected, rtol=1e-9, atol=1e-12):
        raise ValueError(f"{field} differs from the exported result")


def _omission_range(delta: pd.Series, level: str) -> list[float] | None:
    """Drop one entire symbol or time window at a time, keeping both models fixed."""
    groups = delta.groupby(level=level).agg(["sum", "size"])
    if len(groups) < 2:
        return None
    means = (delta.sum() - groups["sum"]) / (len(delta) - groups["size"])
    return [float(means.min()), float(means.max())]


def verify(data: Path) -> dict:
    results = read_json(data / "development_results.json")
    summary = read_json(data / "dataset_summary.json")
    table = pd.read_parquet(data / "candidate_metrics.parquet").set_index("model_view")
    blocks = pd.read_parquet(data / "block_metrics.parquet")
    metrics = results["metrics"]
    if results["evaluation_date"] != DEVELOPMENT_DATE or set(summary["symbols"]) != set(SYMBOLS):
        raise ValueError("development date or equity universe differs from the study configuration")
    days = {day["date"]: day for day in summary["days"]}
    if days[DEVELOPMENT_DATE]["sequence_endpoints"] != results["rows"]:
        raise ValueError("development endpoint count differs from the dataset summary")
    for key in ("messages", "l2_rows", "closed_orders", "feature_rows", "sequence_endpoints"):
        if sum(day[key] for day in days.values()) != summary[key]:
            raise ValueError(f"dataset total differs from the daily counts for {key}")

    if not table.index.is_unique or set(table.index) != set(metrics) or set(blocks.model) != set(metrics) or blocks.model.isna().any():
        raise ValueError("model lists differ across the exported tables")
    windows = range((CLOSE_NS - OPEN_NS + BLOCK_NS - 1) // BLOCK_NS)
    panel = pd.MultiIndex.from_product([SYMBOLS, [DEVELOPMENT_DATE], windows], names=BLOCK_KEYS).sort_values()
    frames = {name: group for name, group in blocks.groupby("model")}
    counts = None
    for name, frame in frames.items():
        ordered = frame.set_index(BLOCK_KEYS).sort_index()
        if not ordered.index.equals(panel):
            raise ValueError(f"incomplete stock/time panel for {name}")
        if counts is None:
            counts = ordered.rows
        if not counts.equals(ordered.rows) or counts.sum() != results["rows"] or not counts.gt(0).all():
            raise ValueError(f"endpoint counts differ for {name}")
        _check(np.average(ordered.log_loss, weights=counts), metrics[name]["log_loss"], f"{name} pooled loss")
        for key in ("macro_f1", "mcc", "directional_auc", "log_loss"):
            _check(table.at[name, key], metrics[name][key], f"{name} {key}")
        cm = np.asarray(metrics[name]["confusion_matrix"])
        if cm.sum() != results["rows"] or cm.sum(axis=1).tolist() != metrics[name]["class_counts"]:
            raise ValueError(f"inconsistent class counts for {name}")
        _check(np.average(ordered.accuracy, weights=counts), cm.trace() / cm.sum(), f"{name} accuracy")

    draws = CONFIG["cpu_models"]["bootstrap_draws"]
    for key, (candidate, reference) in PAIRS.items():
        stats = paired_bootstrap(frames[candidate], frames[reference], draws)
        saved = results["comparisons"][key]
        for field, value in stats.items():
            if field == "per_stock_delta":
                for symbol, loss in value.items():
                    _check(loss, saved[field][symbol], f"{key} {symbol}")
            else:
                _check(value, saved[field], f"{key} {field}")

    candidate, reference = PAIRS["static_flow_vs_static_lgbm"]
    delta = paired_deltas(frames[candidate], frames[reference])
    return {
        "evaluation_date": DEVELOPMENT_DATE,
        "endpoints": results["rows"],
        "model_views_checked": len(metrics),
        "paired_comparisons_checked": len(PAIRS),
        "selected_model": results["champion"],
        "temperature_scaled_static_minus_static_flow": {
            "blocks": len(delta),
            "positive_blocks": int((delta > 0).sum()),
            "endpoint_weighted_mean": float(np.average(delta, weights=counts)),
            "equal_block_mean": float(delta.mean()),
            "block_bootstrap_ci95": results["comparisons"]["static_flow_vs_static_lgbm"]["ci95"],
            "omit_one_symbol": _omission_range(delta, "symbol"),
            "omit_one_time_window": _omission_range(delta, "block"),
        },
    }
