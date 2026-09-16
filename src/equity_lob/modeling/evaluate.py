"""Out-of-time development-day evaluation, champion selection and paired order-flow comparisons."""

from __future__ import annotations

import gc
import shutil
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from equity_lob.config import CONFIG, DEVELOPMENT_DATE, DIRECTION_RULE, ROOT, SYMBOLS, TRAIN_DATES, path, run_dir
from equity_lob.modeling.dataset import BASE, CALIBRATION, CALIBRATION_DATE, cpu_dir, load_cache
from equity_lob.modeling.metrics import PAIRS, block_frame, evaluate, normalize, paired_bootstrap, temperature
from equity_lob.modeling.train import feature_indices
from equity_lob.storage import read_json, write_json

VIEWS = ("none", "temperature")
EXPORTED_TABLES = ("candidate_metrics.parquet", "block_metrics.parquet", "stock_metrics.parquet", "fold_metrics.parquet")


def rule_probabilities(signal: np.ndarray) -> np.ndarray:
    p = np.full((len(signal), 3), 1e-6)
    p[np.arange(len(signal)), np.where(signal > 0, 2, np.where(signal < 0, 0, 1))] = 1 - 2e-6
    return p


def stock_metrics(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict:
    symbols = meta.symbol.to_numpy()
    return {s: evaluate(y[symbols == s], p[symbols == s]) for s in SYMBOLS}


def _scalars(values: dict) -> dict:
    return {k: v for k, v in values.items() if isinstance(v, (int, float, bool))}


def stock_concentration(candidate: np.ndarray, reference: np.ndarray, meta: pd.DataFrame, y: np.ndarray) -> float:
    rows = np.arange(len(y))
    candidate_loss = -np.log(normalize(candidate)[rows, y])
    reference_loss = -np.log(normalize(reference)[rows, y])
    delta = reference_loss - candidate_loss
    by_stock = pd.DataFrame({"symbol": meta.symbol, "delta": delta}).groupby("symbol").delta.mean()
    positive = np.maximum(by_stock, 0)
    return float(positive.max() / positive.sum()) if positive.sum() > 0 else 1.0


def is_eligible(metric: dict, stocks: dict, concentration: float, majority: dict, prior: dict) -> bool:
    return (
        metric["coverage"] == 1
        and metric["probability_finite"]
        and metric["probability_rowsum_valid"]
        and metric["mcc"] > 0
        and metric["directional_auc"] > 0.55
        and metric["macro_f1"] > majority["macro_f1"]
        and metric["log_loss"] < prior["log_loss"]
        and metric["brier"] <= prior["brier"]
        and sum(x["mcc"] > 0 for x in stocks.values()) >= 7
        and concentration <= 0.5
    )


def select_champion(metrics: dict, eligible: dict, registry: dict, index: dict) -> str | None:
    candidates = [k for k, ok in eligible.items() if ok]
    if not candidates:
        return None

    def rank(key: str) -> tuple:
        complexity = (1 if key.startswith("logistic") else 2, len(index[registry[key.split("__")[0]]["family"]]))
        m = metrics[key]
        return m["log_loss"], m["brier"], -m["mcc"], -m["directional_auc"], complexity

    return min(candidates, key=rank)


def increment_level(candidate: dict, reference: dict, comparison: dict, imbalance_log_loss: float) -> tuple[str, int]:
    non_degrading = int(sum(v >= 0 for v in comparison["per_stock_delta"].values()))
    improves = (
        candidate["log_loss"] < reference["log_loss"]
        and candidate["mcc"] >= reference["mcc"]
        and candidate["directional_auc"] >= reference["directional_auc"]
        and comparison["mean_delta"] > 0
    )
    broad = (
        improves
        and comparison["positive_block_fraction"] >= 0.6
        and non_degrading >= 7
        and comparison["max_single_stock_contribution"] <= 0.5
        and candidate["log_loss"] < imbalance_log_loss
    )
    if not broad:
        return "NOT_ESTABLISHED", non_degrading
    return ("STRONG" if comparison["ci95"][0] > 0 else "PRELIMINARY"), non_degrading


def _baselines(X: np.ndarray, n: int, prior: np.ndarray, required: list[str]) -> dict:
    return {
        "majority": np.tile(np.eye(3)[prior.argmax()], (n, 1)),
        "train_prior": np.tile(prior, (n, 1)),
        "imbalance_rule": rule_probabilities(X[:, required.index("imbalance_1")]),
        "microprice_rule": rule_probabilities(X[:, required.index("microprice_minus_mid_spread_scaled")]),
    }


def _train_prior() -> np.ndarray:
    labels = []
    for date in TRAIN_DATES:
        _, meta = load_cache(date)
        labels.append(meta.loc[meta.role == BASE, "y"].to_numpy("int8") if date == CALIBRATION_DATE else meta.y.to_numpy("int8"))
    prior = np.bincount(np.concatenate(labels), minlength=3).astype(float)
    return prior / prior.sum()


def _predict(entry: dict, X: np.ndarray, columns: np.ndarray) -> np.ndarray:
    if entry["type"] == "logistic":
        return joblib.load(ROOT / entry["path"]).predict_proba(X[:, columns])
    return lgb.Booster(model_file=str(ROOT / entry["path"])).predict(X[:, columns], num_iteration=entry["best_iteration"])


def run() -> dict:
    X, meta = load_cache(DEVELOPMENT_DATE, allow_development=True)
    y = meta.y.to_numpy("int8")
    markout = meta.markout.to_numpy(float)
    required, index = feature_indices()
    X_cal, meta_cal = load_cache(CALIBRATION_DATE)
    calibration_rows = meta_cal.role.to_numpy() == CALIBRATION
    X_cal = X_cal[calibration_rows]
    y_cal = meta_cal.loc[calibration_rows, "y"].to_numpy("int8")
    prior = _train_prior()

    probabilities, metrics, stocks, blocks = {}, {}, {}, {}

    def record(name: str, raw: np.ndarray, t: float) -> None:
        for view, p in (("none", raw), ("temperature", temperature(raw, t=t)[0])):
            key = f"{name}__{view}"
            probabilities[key] = p
            metrics[key] = evaluate(y, p, markout)
            stocks[key] = stock_metrics(meta, y, p)
            blocks[key] = block_frame(meta, y, p)

    calibration_baselines = _baselines(X_cal, len(y_cal), prior, required)
    for name, p in _baselines(X, len(y), prior, required).items():
        record(name, p, temperature(calibration_baselines[name], y_cal)[1])

    registry = read_json(cpu_dir() / "model_registry.json")
    temperatures = read_json(cpu_dir() / "temperatures.json")
    prediction_dir = cpu_dir() / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for name, entry in registry.items():
        p = _predict(entry, X, index[entry["family"]])
        p_temp = temperature(p, t=temperatures[name])[0]
        frame = {"row_id": meta.row_id}
        for prefix, values in (("p", p), ("pt", p_temp)):
            for j, cls in enumerate(("down", "stationary", "up")):
                frame[f"{prefix}_{cls}"] = values[:, j].astype("float32")
        pd.DataFrame(frame).to_parquet(prediction_dir / f"{name}.parquet", index=False, compression="zstd")
        record(name, p, temperatures[name])
        gc.collect()

    prior_p = np.tile(prior, (len(y), 1))
    eligible = {}
    for key, p in probabilities.items():
        concentration = stock_concentration(p, prior_p, meta, y)
        metrics[key]["max_single_stock_contribution"] = concentration
        metrics[key]["positive_stock_mcc_count"] = sum(x["mcc"] > 0 for x in stocks[key].values())
        eligible[key] = key.startswith(("logistic_", "lightgbm_")) and is_eligible(
            metrics[key], stocks[key], concentration, metrics["majority__none"], metrics["train_prior__none"]
        )
    champion = select_champion(metrics, eligible, registry, index)

    draws = CONFIG["cpu_models"]["bootstrap_draws"]
    comparisons = {name: paired_bootstrap(blocks[a], blocks[b], draws) for name, (a, b) in PAIRS.items()}
    candidate, reference = PAIRS["static_flow_vs_static_lgbm"]
    level, non_degrading = increment_level(
        metrics[candidate],
        metrics[reference],
        comparisons["static_flow_vs_static_lgbm"],
        metrics["logistic_imbalance_only__temperature"]["log_loss"],
    )

    out = cpu_dir()
    pd.concat([frame.assign(model=key) for key, frame in blocks.items()], ignore_index=True).to_parquet(
        out / "block_metrics.parquet", index=False, compression="zstd"
    )
    pd.DataFrame([{"model_view": k, **_scalars(v)} for k, v in metrics.items()]).to_parquet(out / "candidate_metrics.parquet", index=False)
    pd.DataFrame([{"model_view": k, "symbol": s, **_scalars(v)} for k, per in stocks.items() for s, v in per.items()]).to_parquet(
        out / "stock_metrics.parquet", index=False
    )
    result = {
        "direction_rule": DIRECTION_RULE,
        "evaluation_date": DEVELOPMENT_DATE,
        "rows": int(len(y)),
        "metrics": metrics,
        "per_stock": stocks,
        "comparisons": comparisons,
        "eligible": eligible,
        "champion": champion,
        "message_flow_increment": level,
        "message_flow_non_degrading_stocks": non_degrading,
    }
    write_json(out / "development_results.json", result)
    return result


def export(destination: Path | None = None) -> Path:
    destination = destination or run_dir() / "reports" / "data"
    destination.mkdir(parents=True, exist_ok=True)
    for name in (*EXPORTED_TABLES, "development_results.json"):
        shutil.copy2(cpu_dir() / name, destination / name)
    summary_path = path("artifacts") / "reconstruction" / "summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        for day in summary["days"]:
            partitions = [read_json(p) for p in sorted((path("features") / day["date"]).glob("*/partition.json"))]
            day["feature_rows"] = sum(p["sampled_rows"] for p in partitions)
            day["sequence_endpoints"] = sum(p["sequence_endpoints"] for p in partitions)
        summary["feature_rows"] = sum(day["feature_rows"] for day in summary["days"])
        summary["sequence_endpoints"] = sum(day["sequence_endpoints"] for day in summary["days"])
        write_json(destination / "dataset_summary.json", summary)
    return destination
