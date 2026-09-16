"""Chronological walk-forward tuning and final fitting of logistic and LightGBM direction models."""

from __future__ import annotations

import gc

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier

from equity_lob.config import CONFIG, ROOT, TRAIN_DATES
from equity_lob.features.families import feature_sets
from equity_lob.modeling.dataset import BASE, CALIBRATION, CALIBRATION_DATE, EARLY_STOP, cpu_dir, load_cache, model_features, tuning_mask
from equity_lob.modeling.metrics import evaluate, temperature
from equity_lob.storage import read_json, write_json

SETTINGS = CONFIG["cpu_models"]
SEED = SETTINGS["seed"]
FOLDS = [((TRAIN_DATES[0],), TRAIN_DATES[1]), (TRAIN_DATES[:2], TRAIN_DATES[2])]
LOGISTIC_FAMILIES = ("imbalance_only", "static_book", "message_flow", "full_required")
LIGHTGBM_FAMILIES = (
    "static_book",
    "message_flow",
    "static_plus_message_flow",
    "full_required",
    "full_minus_book_ofi",
    "full_minus_timing",
    "full_minus_liquidity_dynamics",
    "full_minus_lifecycle",
)


def feature_indices() -> tuple[list[str], dict[str, np.ndarray]]:
    required = model_features()
    position = {name: i for i, name in enumerate(required)}
    return required, {k: np.array([position[c] for c in v], dtype=int) for k, v in feature_sets(required).items()}


def fit_logistic(C: float, class_weight: str | None, matrices: list, labels: list, columns: np.ndarray) -> SGDClassifier:
    logistic = SETTINGS["logistic"]
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4 / C,
        max_iter=1,
        tol=None,
        shuffle=False,
        random_state=SEED,
        average=True,
        learning_rate="constant",
        eta0=logistic["eta0"],
    )
    counts = np.bincount(np.concatenate(labels), minlength=3)
    total = sum(len(y) for y in labels)
    weights = total / (3 * np.maximum(counts, 1)) if class_weight == "balanced" else np.ones(3)
    batch = logistic["batch_rows"]
    for _ in range(logistic["epochs"]):
        for X, y in zip(matrices, labels):
            for start in range(0, len(y), batch):
                rows = slice(start, min(start + batch, len(y)))
                model.partial_fit(X[rows][:, columns], y[rows], classes=np.array([0, 1, 2]), sample_weight=weights[y[rows]])
    return model


def lightgbm_params(config: dict) -> tuple[dict, int, int]:
    params = {**SETTINGS["lightgbm_common"], **config, "verbosity": -1}
    rounds = params.pop("num_boost_round")
    early_stopping = params.pop("early_stopping_rounds")
    return params, rounds, early_stopping


def tune() -> dict:
    _, index = feature_indices()
    columns = index["full_required"]
    subsets = {}
    for date in TRAIN_DATES:
        X, meta = load_cache(date)
        mask = tuning_mask(meta)
        subsets[date] = (np.asarray(X[mask]), meta.loc[mask].reset_index(drop=True))

    def labels(date: str) -> np.ndarray:
        return subsets[date][1].y.to_numpy("int8")

    results = {"logistic": [], "lightgbm": []}
    for C in SETTINGS["logistic"]["C"]:
        for class_weight in SETTINGS["logistic"]["class_weight"]:
            scores = []
            for train_dates, validation_date in FOLDS:
                model = fit_logistic(C, class_weight, [subsets[d][0] for d in train_dates], [labels(d) for d in train_dates], columns)
                X_valid = subsets[validation_date][0]
                scores.append(evaluate(labels(validation_date), model.predict_proba(X_valid[:, columns])))
            results["logistic"].append(
                {"C": C, "class_weight": class_weight, "folds": scores, "mean_log_loss": float(np.mean([s["log_loss"] for s in scores]))}
            )
    for config_index, config in enumerate(SETTINGS["lightgbm_grid"]):
        scores = []
        for train_dates, validation_date in FOLDS:
            X_train = np.concatenate([subsets[d][0] for d in train_dates])
            y_train = np.concatenate([labels(d) for d in train_dates])
            X_valid = subsets[validation_date][0]
            params, rounds, early_stopping = lightgbm_params(config)
            model = lgb.train(
                params,
                lgb.Dataset(X_train[:, columns], label=y_train, free_raw_data=True),
                num_boost_round=rounds,
                valid_sets=[lgb.Dataset(X_valid[:, columns], label=labels(validation_date))],
                callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
            )
            scores.append(evaluate(labels(validation_date), model.predict(X_valid[:, columns])))
        results["lightgbm"].append(
            {
                "config_index": config_index,
                "config": config,
                "folds": scores,
                "mean_log_loss": float(np.mean([s["log_loss"] for s in scores])),
            }
        )
    best_logistic = min(results["logistic"], key=lambda x: x["mean_log_loss"])
    best_lightgbm = min(results["lightgbm"], key=lambda x: x["mean_log_loss"])
    selected = {
        "logistic": {k: best_logistic[k] for k in ("C", "class_weight")},
        "lightgbm": best_lightgbm["config"],
        "lightgbm_config_index": best_lightgbm["config_index"],
    }
    write_json(cpu_dir() / "cv_results.json", results)
    write_json(cpu_dir() / "selected_configurations.json", selected)
    fold_metrics(results).to_parquet(cpu_dir() / "fold_metrics.parquet", index=False)
    return selected


def fold_metrics(results: dict) -> pd.DataFrame:
    rows = []
    for model, candidates in results.items():
        for candidate in candidates:
            for fold, scores in enumerate(candidate["folds"], 1):
                scalars = {k: v for k, v in scores.items() if isinstance(v, (int, float, bool))}
                rows.append(
                    {
                        "model": model,
                        "candidate": candidate.get("C", candidate.get("config_index")),
                        "class_weight": str(candidate.get("class_weight")),
                        "fold": fold,
                        **scalars,
                    }
                )
    return pd.DataFrame(rows)


def _final_partitions() -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple, tuple]:
    base, early_stop, calibration = [], None, None
    for date in TRAIN_DATES:
        X, meta = load_cache(date)
        role = meta.role.to_numpy()
        if date == CALIBRATION_DATE:
            base.append((X[role == BASE], meta.loc[role == BASE].y.to_numpy("int8")))
            early_stop = (X[role == EARLY_STOP], meta.loc[role == EARLY_STOP].y.to_numpy("int8"))
            calibration = (X[role == CALIBRATION], meta.loc[role == CALIBRATION].y.to_numpy("int8"))
        else:
            base.append((X, meta.y.to_numpy("int8")))
    return base, early_stop, calibration


def _stacked_base(base: list, columns: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, list]:
    total = sum(len(y) for _, y in base)
    cache = cpu_dir() / "cache"
    paths = [cache / f"final_{name}.npy", cache / f"final_{name}_y.npy"]
    X = np.lib.format.open_memmap(paths[0], mode="w+", dtype="float32", shape=(total, len(columns)))
    y = np.lib.format.open_memmap(paths[1], mode="w+", dtype="int8", shape=(total,))
    position = 0
    for features, labels in base:
        X[position : position + len(labels)] = features[:, columns]
        y[position : position + len(labels)] = labels
        position += len(labels)
    X.flush()
    y.flush()
    return X, y, paths


def final_fit(selected: dict | None = None) -> tuple[dict, dict]:
    selected = selected or read_json(cpu_dir() / "selected_configurations.json")
    _, index = feature_indices()
    base, early_stop, calibration = _final_partitions()
    model_dir = cpu_dir() / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    registry, temperatures = {}, {}
    for family in LOGISTIC_FAMILIES:
        columns = index[family]
        model = fit_logistic(
            selected["logistic"]["C"], selected["logistic"]["class_weight"], [x for x, _ in base], [y for _, y in base], columns
        )
        name = f"logistic_{family}"
        joblib.dump(model, model_dir / f"{name}.joblib")
        registry[name] = {"type": "logistic", "family": family, "path": str((model_dir / f"{name}.joblib").relative_to(ROOT))}
        temperatures[name] = temperature(model.predict_proba(calibration[0][:, columns]), calibration[1])[1]
    for family in LIGHTGBM_FAMILIES:
        columns = index[family]
        X, y, paths = _stacked_base(base, columns, family)
        params, rounds, early_stopping = lightgbm_params(selected["lightgbm"])
        model = lgb.train(
            params,
            lgb.Dataset(X, label=y, free_raw_data=True),
            num_boost_round=rounds,
            valid_sets=[lgb.Dataset(np.asarray(early_stop[0][:, columns]), label=early_stop[1])],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
        )
        name = f"lightgbm_{family}"
        model.save_model(str(model_dir / f"{name}.txt"))
        registry[name] = {
            "type": "lightgbm",
            "family": family,
            "path": str((model_dir / f"{name}.txt").relative_to(ROOT)),
            "best_iteration": model.best_iteration,
        }
        temperatures[name] = temperature(model.predict(calibration[0][:, columns], num_iteration=model.best_iteration), calibration[1])[1]
        del model, X, y
        for p in paths:
            p.unlink()
        gc.collect()
    write_json(cpu_dir() / "model_registry.json", registry)
    write_json(cpu_dir() / "temperatures.json", temperatures)
    return registry, temperatures


def run() -> None:
    final_fit(tune())
