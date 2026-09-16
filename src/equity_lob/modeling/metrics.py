"""Three-class probability metrics, temperature scaling, signal deciles and paired block bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score, log_loss, matthews_corrcoef, roc_auc_score

from equity_lob.config import BLOCK_NS, OPEN_NS

EPS = 1e-12
CLASSES = [0, 1, 2]
BLOCK_KEYS = ["symbol", "date", "block"]
PAIRS = {
    "flow_vs_imbalance_logistic": ("logistic_message_flow__temperature", "logistic_imbalance_only__temperature"),
    "flow_vs_static_lgbm": ("lightgbm_message_flow__temperature", "lightgbm_static_book__temperature"),
    "static_flow_vs_static_lgbm": ("lightgbm_static_plus_message_flow__temperature", "lightgbm_static_book__temperature"),
    "full_vs_static_flow_lgbm": ("lightgbm_full_required__temperature", "lightgbm_static_plus_message_flow__temperature"),
    "lgbm_full_vs_logistic_full": ("lightgbm_full_required__temperature", "logistic_full_required__temperature"),
}


def normalize(probabilities) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, float), EPS, None)
    return p / p.sum(1, keepdims=True)


def temperature(probabilities, y=None, t: float | None = None) -> tuple[np.ndarray, float]:
    log_p = np.log(normalize(probabilities))
    if t is None:

        def objective(z: float) -> float:
            return log_loss(y, normalize(np.exp(log_p / z)), labels=CLASSES)

        t = float(minimize_scalar(objective, bounds=(0.2, 5.0), method="bounded").x)
    return normalize(np.exp(log_p / t)), t


def directional_auc(y, p: np.ndarray) -> float:
    scores = []
    for cls in (0, 2):
        target = (np.asarray(y) == cls).astype(int)
        if len(np.unique(target)) == 2:
            scores.append(roc_auc_score(target, p[:, cls]))
    return float(np.mean(scores)) if scores else float("nan")


def brier(y, p: np.ndarray) -> float:
    return float(np.mean(np.sum((p - np.eye(3)[np.asarray(y, int)]) ** 2, axis=1)))


def ece(y, p: np.ndarray, bins: int = 15) -> float:
    confidence = p.max(1)
    hit = p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence >= low) & (confidence < (high if high < 1 else high + EPS))
        if mask.any():
            total += mask.mean() * abs(hit[mask].mean() - confidence[mask].mean())
    return float(total)


def signal_deciles(score: np.ndarray, markout: np.ndarray) -> dict:
    # The prior and majority baselines have no ranking. Array order would
    # otherwise create an apparent spread between arbitrary groups.
    if len(score) < 10 or np.ptp(score) == 0:
        return {"spearman_ic": None, "decile_means": None, "decile_monotonicity": None, "top_minus_bottom": None}
    decile = np.minimum(np.argsort(np.argsort(score)) * 10 // len(score), 9)
    means = [float(np.mean(markout[decile == i])) for i in range(10)]
    return {
        "spearman_ic": float(spearmanr(score, markout).statistic) if np.ptp(markout) else None,
        "decile_means": means,
        "decile_monotonicity": float(spearmanr(np.arange(10), means).statistic) if np.ptp(means) else None,
        "top_minus_bottom": float(means[-1] - means[0]),
    }


def evaluate(y, probabilities, markout=None) -> dict:
    p = normalize(probabilities)
    prediction = p.argmax(1)
    cm = confusion_matrix(y, prediction, labels=CLASSES)
    support = cm.sum(axis=1)
    present = support > 0
    out = {
        "macro_f1": float(f1_score(y, prediction, labels=CLASSES, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, prediction)) if present.sum() > 1 else 0.0,
        "balanced_accuracy": float(np.mean(cm.diagonal()[present] / support[present])),
        "directional_auc": directional_auc(y, p),
        "log_loss": float(log_loss(y, p, labels=CLASSES)),
        "brier": brier(y, p),
        "ece": ece(y, p),
        "coverage": 1.0,
        "confusion_matrix": cm.tolist(),
        "class_counts": support.tolist(),
        "probability_finite": bool(np.isfinite(p).all()),
        "probability_rowsum_valid": bool(np.allclose(p.sum(1), 1, atol=1e-6)),
    }
    if markout is not None:
        out.update(signal_deciles(p[:, 2] - p[:, 0], markout))
    return out


def block_frame(meta: pd.DataFrame, y, probabilities) -> pd.DataFrame:
    p = normalize(probabilities)
    loss = -np.log(p[np.arange(len(y)), np.asarray(y, int)])
    block = ((meta.timestamp_ns.to_numpy() - OPEN_NS) // BLOCK_NS).astype(int)
    frame = pd.DataFrame(
        {
            "symbol": meta.symbol.to_numpy(),
            "date": meta.date.to_numpy(),
            "block": block,
            "loss": loss,
            "hit": p.argmax(1) == y,
        }
    )
    return frame.groupby(BLOCK_KEYS, as_index=False).agg(log_loss=("loss", "mean"), accuracy=("hit", "mean"), rows=("loss", "size"))


def paired_deltas(candidate: pd.DataFrame, reference: pd.DataFrame) -> pd.Series:
    """Return reference minus candidate loss on a one-to-one, equally weighted block panel."""
    left, right = (frame.set_index(BLOCK_KEYS).sort_index() for frame in (candidate, reference))
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError("duplicate stock/date/block keys in paired comparison")
    if left.empty or not left.index.equals(right.index) or left.index.to_frame(index=False).isna().any().any():
        raise ValueError("paired comparisons require identical, nonempty stock/date/block keys")
    if "rows" in left or "rows" in right:
        if "rows" not in left or "rows" not in right or not left.rows.equals(right.rows) or not left.rows.gt(0).all():
            raise ValueError("paired blocks must contain the same positive number of endpoints")
    delta = right.log_loss - left.log_loss
    if not np.isfinite(delta.to_numpy(float)).all():
        raise ValueError("paired blocks contain nonfinite loss")
    return delta.rename("delta")


def paired_bootstrap(candidate: pd.DataFrame, reference: pd.DataFrame, draws: int = 10_000, seed: int = 20260908) -> dict:
    paired = paired_deltas(candidate, reference)
    delta = paired.to_numpy()
    rng = np.random.default_rng(seed)
    n = len(delta)
    simulated = np.empty(draws)
    for i in range(draws):
        simulated[i] = delta[rng.integers(0, n, n)].mean()
    by_stock = paired.groupby(level="symbol").mean()
    positive = np.maximum(by_stock, 0)
    concentration = float(positive.max() / positive.sum()) if positive.sum() > 0 else 1.0
    return {
        "blocks": n,
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "ci95": [float(x) for x in np.quantile(simulated, [0.025, 0.975])],
        "positive_block_fraction": float((delta > 0).mean()),
        "positive_stock_count": int((by_stock > 0).sum()),
        "max_single_stock_contribution": concentration,
        "per_stock_delta": {str(k): float(v) for k, v in by_stock.items()},
    }
