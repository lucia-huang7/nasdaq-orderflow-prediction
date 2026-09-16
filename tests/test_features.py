"""Causality, alignment and family-coverage tests for book, flow, lifecycle and label features."""

import numpy as np
import pandas as pd
import pytest

from equity_lob.config import CLOSE_NS, SYMBOLS, universe_hash
from equity_lob.features.book import static_features
from equity_lob.features.families import FAMILIES, family, feature_sets, required_features
from equity_lob.features.flow import rolling_flow
from equity_lob.features.labels import DOWN, INELIGIBLE, STATIONARY, UP, labels
from equity_lob.features.lifecycle import enrich_message_lifecycle
from equity_lob.features.sampling import keep_id, row_id
from equity_lob.features.transforms import apply_frame, feature_order, nonlinear


def book(timestamps=(100_000_000, 150_000_000, 210_000_000)):
    n = len(timestamps)
    data = {
        "timestamp_ns": list(timestamps),
        "source_message_sequence": list(range(2, 2 + n)),
        "midpoint": [10, 10, 10.01][:n],
        "spread": [0.02] * n,
        "microprice": [10, 10.001, 10.011][:n],
    }
    for i in range(1, 11):
        data |= {
            f"bid_price_{i}": [10 - i * 0.01] * n,
            f"ask_price_{i}": [10 + i * 0.01] * n,
            f"bid_size_{i}": [100] * n,
            f"ask_size_{i}": [100] * n,
        }
    return pd.DataFrame(data)


def messages():
    return pd.DataFrame(
        {
            "timestamp_ns": [90_000_000, 100_000_000, 111_000_000],
            "message_sequence": [1, 2, 3],
            "message_type": ["A", "X", "A"],
            "side": ["B", "", "S"],
            "shares": [10, 4, 7],
            "price": [10.0, np.nan, 10.01],
            "order_reference_number": [1, 1, 2],
            "new_order_reference_number": [-1, -1, -1],
        }
    )


def all_features(frame=None):
    frame = book() if frame is None else frame
    return pd.concat([static_features(frame), rolling_flow(frame, enrich_message_lifecycle(messages()))], axis=1)


def test_universe_hash_matches_published_value():
    assert universe_hash() == "ccaa195383264857ce3e79e8827a02e36ef38218a180a283e269601420bce0df" and len(SYMBOLS) == 10


def test_row_id_stable_sensitive_and_sampling_deterministic():
    a = row_id("d", "S", "R", 1, 2, 3)
    assert a == row_id("d", "S", "R", 1, 2, 3) and a != row_id("d", "S", "R", 2, 2, 3) and len(a) == 64
    assert keep_id(a) == keep_id(a)


def test_static_features_finite_and_balanced_book():
    x = static_features(book())
    assert np.isfinite(x.to_numpy()).all() and (x.imbalance_10 == 0).all()


def test_l1_l5_ofi_hand_calculation():
    frame = book((1, 2))
    frame.loc[1, "bid_size_1"] = 120
    frame.loc[1, "ask_size_1"] = 80
    x = static_features(frame)
    assert x.loc[1, "ofi_l1_event"] == 40 and x.loc[1, "ofi_l5_event"] == 40
    assert np.isclose(x.loc[1, "normalized_ofi_10ms"], 40 / 200) and np.isclose(x.loc[1, "normalized_ofi_l5_10ms"], 40 / 1000)


def test_lifecycle_passive_side_and_quantities():
    x = enrich_message_lifecycle(messages())
    assert list(x.passive_side) == ["B", "B", "S"] and list(x.effective_shares) == [10, 4, 7]


def test_window_excludes_left_edge_and_includes_current_timestamp():
    x = rolling_flow(book((100_000_000,)), enrich_message_lifecycle(messages()))
    assert x.loc[0, "add_B_count_10ms"] == 0 and x.loc[0, "add_S_count_10ms"] == 0
    assert x.loc[0, "cancel_B_count_10ms"] == 1


def test_same_timestamp_later_sequence_is_excluded():
    frame = book((100_000_000,))
    frame["source_message_sequence"] = [2]
    m = messages()
    m.loc[2, "timestamp_ns"] = 100_000_000
    assert rolling_flow(frame, enrich_message_lifecycle(m)).loc[0, "add_S_count_10ms"] == 0


def test_same_price_replenishment_is_causal():
    m = pd.DataFrame(
        {
            "timestamp_ns": [1, 2, 3, 4],
            "message_sequence": [1, 2, 3, 4],
            "message_type": ["A", "X", "A", "A"],
            "side": ["B", "", "B", "B"],
            "shares": [10, 6, 4, 5],
            "price": [10.0, np.nan, 10.0, 10.01],
            "order_reference_number": [1, 1, 2, 3],
            "new_order_reference_number": [-1] * 4,
        }
    )
    assert list(enrich_message_lifecycle(m).replenishment_shares) == [0, 0, 4, 0]


def test_future_messages_do_not_change_past_lifecycle_rows():
    changed = messages()
    changed.loc[2, "shares"] = 700
    pd.testing.assert_frame_equal(enrich_message_lifecycle(messages()).iloc[:2], enrich_message_lifecycle(changed).iloc[:2])


def test_inter_arrival_ignores_gap_before_window():
    frame = book((100_000_000,))
    frame["source_message_sequence"] = [3]
    m = messages()
    m.timestamp_ns = [1_000_000, 95_000_000, 100_000_000]
    assert rolling_flow(frame, enrich_message_lifecycle(m)).loc[0, "inter_arrival_mean_ms_10ms"] == 5


def test_replace_removed_and_added_shares_are_distinct():
    m = pd.DataFrame(
        {
            "timestamp_ns": [1, 2],
            "message_sequence": [1, 2],
            "message_type": ["A", "U"],
            "side": ["B", ""],
            "shares": [10, 7],
            "price": [10.0, 10.01],
            "order_reference_number": [1, 1],
            "new_order_reference_number": [-1, 2],
        }
    )
    x = enrich_message_lifecycle(m)
    assert x.loc[1, "effective_shares"] == 10 and x.loc[1, "replace_added_shares"] == 7
    frame = book((2,))
    frame["source_message_sequence"] = [2]
    y = rolling_flow(frame, x)
    assert y.loc[0, "replace_B_removed_shares_10ms"] == 10 and y.loc[0, "replace_B_added_shares_10ms"] == 7


def test_clock_labels_use_last_state_at_or_before_target():
    x = labels(book())
    assert x.loc[0, "label_mid_50ms"] == 0 and np.isclose(x.loc[1, "label_mid_100ms"], 0.5)
    assert not x.loc[0, "eligible_event_10"]


def test_labels_ineligible_after_close():
    assert not labels(book((CLOSE_NS - 5_000_000, CLOSE_NS - 1_000_000, CLOSE_NS - 100_000))).loc[0, "eligible_clock_10ms"]


@pytest.mark.parametrize("start", [10.0, 100.0, 1234.56])
def test_half_tick_boundary_is_symmetric(start):
    x = book((0, 100_000_000, 200_000_000))
    x["midpoint"] = [start, start + 0.005, start]
    assert labels(x, direction_rule="itch_units").label_direction_100ms.tolist() == [UP, DOWN, STATIONARY]


def test_direction_preserves_subthreshold_moves_and_rejects_missing_quotes():
    x = book((0, 100_000_000, 200_000_000))
    x["midpoint"] = [100, 100.00495, np.nan]
    y = labels(x, direction_rule="itch_units")
    assert y.label_direction_100ms.tolist() == [STATIONARY, INELIGIBLE, INELIGIBLE]
    assert y.eligible_clock_100ms.tolist() == [True, False, False]


def test_legacy_labels_preserve_published_float_comparison():
    x = book((0, 100_000_000))
    x["midpoint"] = [100, 100.005]
    assert labels(x, direction_rule="legacy_float").label_direction_100ms.iloc[0] == STATIONARY


def test_feature_families_cover_published_counts(tmp_path):
    raw = pd.concat(
        [
            pd.DataFrame({"row_id": ["0" * 64] * 2, "event_index": [1, 2], "timestamp_ns": [1, 2]}),
            all_features(book((100_000_000, 111_000_000))),
        ],
        axis=1,
    )
    path = tmp_path / "raw.parquet"
    raw.to_parquet(path, index=False)
    order = feature_order(path)
    required = required_features(order)
    counts = {f: sum(family(c) == f for c in order) for f in FAMILIES}
    assert len(order) == 422 and len(required) == 382
    assert counts == {
        "STATIC_BOOK": 60,
        "MESSAGE_FLOW": 210,
        "BOOK_OFI": 27,
        "TIMING": 25,
        "LIQUIDITY_DYNAMICS": 45,
        "LIFECYCLE": 15,
        "OPTIONAL": 40,
    }
    sets = feature_sets(required)
    assert len(sets["static_plus_message_flow"]) == 270 and sets["imbalance_only"] == ["imbalance_1", "imbalance_5", "imbalance_10"]


def test_feature_order_excludes_identity_and_absolute_prices(tmp_path):
    path = tmp_path / "x.parquet"
    pd.DataFrame(
        {
            "trading_date": ["d"],
            "row_id": ["0" * 64],
            "event_index": [1],
            "timestamp_ns": [2],
            "sampling_weight": [5],
            "midpoint": [10.0],
            "microprice": [10.1],
            "spread_ticks": [1.0],
        }
    ).to_parquet(path, index=False)
    assert feature_order(path) == ["spread_ticks"]


def test_nonlinear_transforms():
    a = np.array([-3.0, 0.0, 3.0])
    np.testing.assert_allclose(nonlinear(a, "signed_log1p"), np.sign(a) * np.log1p(np.abs(a)))
    np.testing.assert_allclose(nonlinear(a, "log1p_nonnegative"), np.log1p(np.maximum(a, 0)))


def test_apply_frame_fills_winsorizes_and_standardizes():
    frame = pd.DataFrame({"row_id": ["0" * 64, "1" * 64], "x": [np.nan, 100.0]})
    stats = {
        "feature_order": ["x"],
        "columns": {"x": {"missing_fill": 2.0, "winsor_low": 0.0, "winsor_high": 4.0, "nonlinear": "identity", "mean": 2.0, "std": 2.0}},
    }
    out = apply_frame(frame, stats)
    assert out.x.tolist() == [0.0, 1.0] and list(out.columns) == ["row_id", "x"]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("imbalance_1", "STATIC_BOOK"),
        ("ofi_l5_100ms", "BOOK_OFI"),
        ("burstiness_10ms", "TIMING"),
        ("queue_depletion_50ms", "LIQUIDITY_DYNAMICS"),
        ("cancel_age_available_10ms", "LIFECYCLE"),
        ("add_B_count_10ms", "MESSAGE_FLOW"),
        ("young_order_cancel_share_10ms", "OPTIONAL"),
    ],
)
def test_family_assignment(name, expected):
    assert family(name) == expected
