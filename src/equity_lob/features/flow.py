"""Rolling message-flow, liquidity, timing and lifecycle features over strictly historical windows."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from equity_lob.config import CONFIG
from equity_lob.features.book import WINDOWS_MS, prefix_sum, safe_ratio, window_sum

YOUNG_ORDER_MS: float = CONFIG["features"]["young_order_ms"]
SIDES = ("B", "S")
EVENT_GROUPS = {
    "add": ("A", "F"),
    "cancel": ("X",),
    "delete": ("D",),
    "execute": ("E", "C"),
    "replace": ("U",),
    "trade": ("P", "Q"),
}
AGE_GROUPS = {"execute": ("E", "C"), "cancel": ("X",), "delete": ("D",)}
EXECUTION_TYPES = ("E", "C")


def rolling_unique(references: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    counts: dict[int, int] = {}
    lo = hi = 0
    out = np.empty(len(left), dtype=float)
    for i, (want_lo, want_hi) in enumerate(zip(left, right)):
        while hi < want_hi:
            reference = int(references[hi])
            hi += 1
            if reference > 0:
                counts[reference] = counts.get(reference, 0) + 1
        while lo < want_lo:
            reference = int(references[lo])
            lo += 1
            if reference > 0:
                counts[reference] -= 1
                if counts[reference] == 0:
                    del counts[reference]
        out[i] = len(counts)
    return out


def rolling_flow(book: pd.DataFrame, messages: pd.DataFrame) -> pd.DataFrame:
    endpoint_time = book.timestamp_ns.to_numpy(np.int64)
    endpoint_sequence = book.source_message_sequence.to_numpy(np.int64)
    message_time = messages.timestamp_ns.to_numpy(np.int64)
    message_sequence = messages.message_sequence.to_numpy(np.int64)
    kind = messages.message_type.to_numpy()
    side = messages.passive_side.fillna("").to_numpy()
    shares = messages.effective_shares.fillna(0).to_numpy(float)
    replace_added = messages.replace_added_shares.to_numpy(float)
    replenished = messages.replenishment_shares.to_numpy(float)
    ages = messages.realized_age_ms.to_numpy(float)
    fill_ratio = messages.partial_fill_ratio.to_numpy(float)
    latency = messages.replenishment_latency_ms.to_numpy(float)
    references = messages.order_reference_number.to_numpy(np.int64)
    top_depth = np.maximum(1.0, book["bid_size_1"].to_numpy(float) + book["ask_size_1"].to_numpy(float))

    event_prefix = {}
    for name, codes in EVENT_GROUPS.items():
        for sd in SIDES:
            mask = np.isin(kind, codes) & (side == sd)
            event_prefix[f"{name}_{sd}_count"] = prefix_sum(mask.astype(float))
            event_prefix[f"{name}_{sd}_shares"] = prefix_sum(np.where(mask, shares, 0.0))

    is_replace = kind == "U"
    replace_sign = np.where(side == "B", 1.0, np.where(side == "S", -1.0, 0.0))
    replace_net_prefix = prefix_sum(np.where(is_replace, replace_sign * (replace_added - shares), 0.0))
    replace_prefix = {
        sd: (
            prefix_sum(np.where(is_replace & (side == sd), shares, 0.0)),
            prefix_sum(np.where(is_replace & (side == sd), replace_added, 0.0)),
        )
        for sd in SIDES
    }
    replenished_prefix = prefix_sum(replenished)
    side_replenished_prefix = {sd: prefix_sum(np.where(side == sd, replenished, 0.0)) for sd in SIDES}

    gaps_ms = np.diff(message_time) / 1e6
    gap_prefix = prefix_sum(gaps_ms)
    gap_square_prefix = prefix_sum(gaps_ms * gaps_ms)

    age_prefix = {}
    for name, codes in AGE_GROUPS.items():
        mask = np.isin(kind, codes) & np.isfinite(ages)
        age_prefix[name] = (prefix_sum(np.where(mask, ages, 0.0)), prefix_sum(mask))
    fill_mask = np.isin(kind, EXECUTION_TYPES) & np.isfinite(fill_ratio)
    fill_prefix = (prefix_sum(np.where(fill_mask, fill_ratio, 0.0)), prefix_sum(fill_mask))
    young_cancel_prefix = prefix_sum((kind == "X") & np.isfinite(ages) & (ages <= YOUNG_ORDER_MS))
    cancel_prefix = prefix_sum(kind == "X")
    latency_mask = np.isfinite(latency)
    latency_prefix = (prefix_sum(np.where(latency_mask, latency, 0.0)), prefix_sum(latency_mask))

    right = np.searchsorted(message_sequence, endpoint_sequence, side="right")
    last_execution = np.maximum.accumulate(np.where(np.isin(kind, EXECUTION_TYPES), np.arange(len(message_time)), -1))
    prior_execution = np.where(right > 0, last_execution[np.maximum(right - 1, 0)], -1)
    since_execution = np.where(prior_execution >= 0, (endpoint_time - message_time[np.maximum(prior_execution, 0)]) / 1e6, -1.0)
    execution_available = (prior_execution >= 0).astype(float)
    last_in_window = np.maximum(right - 1, 0)

    result = {}
    for w in WINDOWS_MS:
        left = np.searchsorted(message_time, endpoint_time - w * 1_000_000, side="right")
        windowed = partial(window_sum, left=left, right=right)
        values = {name: windowed(prefix) for name, prefix in event_prefix.items()}
        for name, value in values.items():
            result[f"{name}_{w}ms"] = value

        add = values["add_B_shares"] - values["add_S_shares"]
        cancel = -values["cancel_B_shares"] + values["cancel_S_shares"]
        delete = -values["delete_B_shares"] + values["delete_S_shares"]
        execute = -values["execute_B_shares"] + values["execute_S_shares"]
        replace = windowed(replace_net_prefix)
        result[f"message_ofi_{w}ms"] = add + cancel + delete + execute
        result[f"signed_add_pressure_{w}ms"] = add
        result[f"signed_cancel_pressure_{w}ms"] = cancel
        result[f"signed_delete_pressure_{w}ms"] = delete
        result[f"signed_execute_pressure_{w}ms"] = execute
        result[f"signed_replace_pressure_{w}ms"] = replace
        result[f"net_order_flow_{w}ms"] = add + cancel + delete + execute + replace
        result[f"normalized_message_ofi_{w}ms"] = result[f"message_ofi_{w}ms"] / top_depth
        for sd in SIDES:
            removed_prefix, added_prefix = replace_prefix[sd]
            result[f"replace_{sd}_removed_shares_{w}ms"] = windowed(removed_prefix)
            result[f"replace_{sd}_added_shares_{w}ms"] = windowed(added_prefix)
        result[f"visible_execution_imbalance_{w}ms"] = execute

        total_added = values["add_B_shares"] + values["add_S_shares"]
        result[f"cancel_to_add_ratio_{w}ms"] = safe_ratio(values["cancel_B_shares"] + values["cancel_S_shares"], total_added)
        result[f"execution_to_add_ratio_{w}ms"] = safe_ratio(values["execute_B_shares"] + values["execute_S_shares"], total_added)
        result[f"event_arrival_intensity_{w}ms"] = (right - left) / (w / 1000.0)

        depletion = {sd: sum(values[f"{name}_{sd}_shares"] for name in ("cancel", "delete", "execute")) for sd in SIDES}
        total_removed = depletion["B"] + depletion["S"]
        replenished_window = windowed(replenished_prefix)
        result[f"replenishment_shares_{w}ms"] = replenished_window
        result[f"replenishment_ratio_{w}ms"] = safe_ratio(replenished_window, total_removed)
        result[f"queue_depletion_{w}ms"] = total_removed
        result[f"net_replenishment_{w}ms"] = replenished_window - total_removed
        result[f"depth_consumed_{w}ms"] = values["execute_B_shares"] + values["execute_S_shares"]
        for sd in SIDES:
            result[f"{sd}_replenishment_shares_{w}ms"] = windowed(side_replenished_prefix[sd])
            result[f"{sd}_depletion_shares_{w}ms"] = depletion[sd]

        count = right - left
        gap_count = np.maximum(count - 1, 0)
        mean_gap = safe_ratio(gap_prefix[last_in_window] - gap_prefix[left], gap_count)
        mean_square_gap = safe_ratio(gap_square_prefix[last_in_window] - gap_square_prefix[left], gap_count)
        std_gap = np.sqrt(np.maximum(mean_square_gap - mean_gap * mean_gap, 0))
        result[f"inter_arrival_mean_ms_{w}ms"] = mean_gap
        result[f"inter_arrival_std_ms_{w}ms"] = std_gap
        result[f"burstiness_{w}ms"] = safe_ratio(std_gap - mean_gap, std_gap + mean_gap)
        result[f"message_count_{w}ms"] = count
        result[f"unique_order_count_{w}ms"] = rolling_unique(references, left, right)

        for name, (sum_prefix, count_prefix) in age_prefix.items():
            observed = windowed(count_prefix)
            result[f"mean_realized_{name}_age_ms_{w}ms"] = safe_ratio(windowed(sum_prefix), observed)
            result[f"{name}_age_available_{w}ms"] = (observed > 0).astype(float)
        fills = windowed(fill_prefix[1])
        result[f"mean_partial_fill_ratio_{w}ms"] = safe_ratio(windowed(fill_prefix[0]), fills)
        result[f"partial_fill_available_{w}ms"] = (fills > 0).astype(float)
        result[f"young_order_cancel_share_{w}ms"] = safe_ratio(windowed(young_cancel_prefix), windowed(cancel_prefix))
        latencies = windowed(latency_prefix[1])
        result[f"mean_replenishment_latency_ms_{w}ms"] = safe_ratio(windowed(latency_prefix[0]), latencies)
        result[f"replenishment_latency_available_{w}ms"] = (latencies > 0).astype(float)
        result[f"time_since_last_execution_ms_{w}ms"] = since_execution
        result[f"last_execution_available_{w}ms"] = execution_available
    return pd.DataFrame(result, index=book.index)
