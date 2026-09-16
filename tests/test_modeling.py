"""Split guards, probability metrics, bootstrap, champion selection and order-flow increment tests."""

import numpy as np
import pandas as pd
import pytest

from equity_lob.config import DEVELOPMENT_DATE, LOCKED_DATES, TRAIN_DATES, require_unlocked
from equity_lob.modeling.dataset import tuning_mask
from equity_lob.modeling.evaluate import increment_level, rule_probabilities, select_champion
from equity_lob.modeling.metrics import block_frame, brier, directional_auc, ece, evaluate, normalize, paired_bootstrap, temperature


@pytest.mark.parametrize("date", LOCKED_DATES)
def test_locked_dates_are_rejected(date):
    with pytest.raises(PermissionError):
        require_unlocked(date, allow_development=True)


def test_development_date_requires_explicit_access():
    with pytest.raises(PermissionError):
        require_unlocked(DEVELOPMENT_DATE)
    require_unlocked(DEVELOPMENT_DATE, allow_development=True)
    require_unlocked(TRAIN_DATES[0])
    with pytest.raises(ValueError):
        require_unlocked("2020-01-01")


def test_tuning_subset_is_label_independent():
    meta = pd.DataFrame({"row_id": ["0" * 64, "f" * 64]})
    assert np.array_equal(tuning_mask(meta), tuning_mask(meta.assign(y=[0, 2])))


def test_rule_baseline_maps_sign_to_class():
    assert rule_probabilities(np.array([-1, 0, 1])).argmax(1).tolist() == [0, 1, 2]


def test_normalization_and_temperature_bounds():
    p = normalize([[0.2, 0.3, 0.5], [0.1, 0.8, 0.1]])
    q, t = temperature(p, np.array([2, 1]))
    assert np.allclose(q.sum(1), 1) and 0.2 <= t <= 5


def test_metrics_keep_three_classes_when_one_is_missing():
    x = evaluate(np.array([1, 1]), np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1]]))
    assert len(x["confusion_matrix"]) == 3 and x["class_counts"] == [0, 2, 0]
    assert x["balanced_accuracy"] == 1 and x["mcc"] == 0


def test_directional_auc_brier_and_ece():
    y = np.array([0, 1, 2])
    p = np.eye(3) * 0.8 + 0.2 / 3
    assert directional_auc(y, p) > 0.9 and brier(y, p) >= 0
    assert np.isfinite(ece(np.array([0, 1]), np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])))


def test_signal_deciles_are_monotone_for_ordered_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 1000)
    p = normalize(np.column_stack([1 - np.linspace(0, 1, 1000), np.full(1000, 0.5), np.linspace(0, 1, 1000)]))
    x = evaluate(y, p, markout=np.linspace(-1, 1, 1000))
    assert x["decile_monotonicity"] == pytest.approx(1.0) and x["top_minus_bottom"] > 0


def test_constant_prior_does_not_create_an_artificial_decile_spread():
    y = np.tile([0, 1, 2], 10)
    report = evaluate(y, np.tile([0.1, 0.8, 0.1], (len(y), 1)), markout=np.arange(len(y)))
    assert report["spearman_ic"] is None and report["top_minus_bottom"] is None
    assert report["decile_means"] is None


def test_block_aggregation_and_deterministic_bootstrap():
    meta = pd.DataFrame({"symbol": ["A"] * 2, "date": ["d"] * 2, "timestamp_ns": [34_200_000_000_000, 34_200_000_000_001]})
    assert len(block_frame(meta, np.array([0, 1]), np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]]))) == 1
    candidate = pd.DataFrame({"symbol": ["A", "B"], "date": ["d", "d"], "block": [0, 0], "log_loss": [0.2, 0.3]})
    reference = candidate.assign(log_loss=[0.3, 0.4])
    first = paired_bootstrap(candidate, reference, 100, 7)
    assert first == paired_bootstrap(candidate, reference, 100, 7) and first["positive_block_fraction"] == 1.0


def test_champion_selection():
    assert select_champion({}, {}, {}, {}) is None
    metrics = {k: {"log_loss": 0.2, "brier": 0.1, "mcc": 0.3, "directional_auc": 0.7} for k in ("logistic_a__none", "lightgbm_b__none")}
    registry = {"logistic_a": {"family": "a"}, "lightgbm_b": {"family": "b"}}
    assert select_champion(metrics, {k: True for k in metrics}, registry, {"a": [1], "b": [1]}) == "logistic_a__none"
    metrics["lightgbm_b__none"]["log_loss"] = 0.1
    assert select_champion(metrics, {k: True for k in metrics}, registry, {"a": [1], "b": [1]}) == "lightgbm_b__none"


def test_increment_levels():
    a = {"log_loss": 0.1, "mcc": 0.3, "directional_auc": 0.7}
    b = {"log_loss": 0.2, "mcc": 0.2, "directional_auc": 0.6}
    c = {
        "mean_delta": 0.1,
        "positive_block_fraction": 0.7,
        "max_single_stock_contribution": 0.4,
        "ci95": [0.01, 0.2],
        "per_stock_delta": {str(i): 0.1 for i in range(10)},
    }
    assert increment_level(a, b, c, 0.3)[0] == "STRONG"
    c["ci95"][0] = -0.1
    assert increment_level(a, b, c, 0.3)[0] == "PRELIMINARY"
    c["mean_delta"] = -0.1
    assert increment_level(a, b, c, 0.3)[0] == "NOT_ESTABLISHED"


@pytest.mark.parametrize("fault", ["missing", "duplicate", "nonfinite", "row_count"])
def test_paired_comparison_rejects_unmatched_or_invalid_blocks(fault):
    a = pd.DataFrame({"symbol": ["A", "B"], "date": ["d", "d"], "block": [0, 0], "rows": [10, 20], "log_loss": [0.2, 0.3]})
    b = a.copy()
    if fault == "missing":
        b = b.iloc[:1]
    elif fault == "duplicate":
        b = pd.concat([b, b.iloc[:1]])
    elif fault == "nonfinite":
        b.loc[0, "log_loss"] = np.nan
    else:
        b.loc[0, "rows"] += 1
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, draws=10)


def test_bootstrap_pairs_by_key_regardless_of_input_order():
    a = pd.DataFrame({"symbol": ["A", "B"], "date": ["d", "d"], "block": [0, 0], "log_loss": [0.2, 0.3]})
    b = a.assign(log_loss=[0.25, 0.9])
    assert paired_bootstrap(a, b, draws=31) == paired_bootstrap(a.iloc[::-1], b, draws=31)
