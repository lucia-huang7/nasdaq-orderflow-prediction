"""Static Top-10 depth features and multi-level order-flow imbalance from consecutive book states."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_lob.config import CONFIG, DEPTH, TICK

WINDOWS_MS: tuple[int, ...] = tuple(CONFIG["features"]["flow_windows_ms"])
OFI_LEVELS: int = CONFIG["features"]["ofi_levels"]
IMBALANCE_DEPTHS = (1, 5, 10)


def safe_ratio(numerator, denominator) -> np.ndarray:
    out = np.zeros_like(np.asarray(numerator, dtype="float64"))
    np.divide(numerator, denominator, out=out, where=np.asarray(denominator) != 0)
    return out


def window_sum(cumulative: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return cumulative[right] - cumulative[left]


def prefix_sum(values: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(values)]


def _levels(book: pd.DataFrame, side: str, kind: str) -> np.ndarray:
    return np.column_stack([book[f"{side}_{kind}_{i}"].to_numpy(float) for i in range(1, DEPTH + 1)])


def level_ofi(bid_price: np.ndarray, bid_size: np.ndarray, ask_price: np.ndarray, ask_size: np.ndarray) -> np.ndarray:
    ofi = np.zeros(len(bid_price))
    ofi[1:] = (
        (bid_price[1:] >= bid_price[:-1]) * bid_size[1:]
        - (bid_price[1:] <= bid_price[:-1]) * bid_size[:-1]
        - (ask_price[1:] <= ask_price[:-1]) * ask_size[1:]
        + (ask_price[1:] >= ask_price[:-1]) * ask_size[:-1]
    )
    return ofi


def static_features(book: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=book.index)
    bid_price, ask_price = _levels(book, "bid", "price"), _levels(book, "ask", "price")
    bid_size, ask_size = _levels(book, "bid", "size"), _levels(book, "ask", "size")
    mid = book.midpoint.to_numpy(float)
    spread = book.spread.to_numpy(float)
    microprice = book.microprice.to_numpy(float)

    out["spread_ticks"] = spread / TICK
    out["spread_bps"] = safe_ratio(spread, mid) * 1e4
    out["midpoint"] = mid
    out["microprice"] = microprice
    out["microprice_minus_mid_spread_scaled"] = safe_ratio(microprice - mid, spread)
    for k in IMBALANCE_DEPTHS:
        bid_depth = bid_size[:, :k].sum(1)
        ask_depth = ask_size[:, :k].sum(1)
        out[f"cumulative_bid_depth_{k}"] = bid_depth
        out[f"cumulative_ask_depth_{k}"] = ask_depth
        out[f"imbalance_{k}"] = safe_ratio(bid_depth - ask_depth, bid_depth + ask_depth)
    for i in range(DEPTH):
        out[f"bid_size_{i + 1}"] = bid_size[:, i]
        out[f"ask_size_{i + 1}"] = ask_size[:, i]
        out[f"bid_distance_ticks_{i + 1}"] = (mid - bid_price[:, i]) / TICK
        out[f"ask_distance_ticks_{i + 1}"] = (ask_price[:, i] - mid) / TICK
    level_weights = np.arange(1, DEPTH + 1)
    out["bid_weighted_depth"] = (bid_size * level_weights).sum(1)
    out["ask_weighted_depth"] = (ask_size * level_weights).sum(1)
    out["bid_slope"] = safe_ratio(bid_size[:, -1] - bid_size[:, 0], np.nan_to_num(bid_price[:, 0] - bid_price[:, -1], nan=0))
    out["ask_slope"] = safe_ratio(ask_size[:, -1] - ask_size[:, 0], np.nan_to_num(ask_price[:, -1] - ask_price[:, 0], nan=0))
    out["bid_top_concentration"] = safe_ratio(bid_size[:, 0], bid_size.sum(1))
    out["ask_top_concentration"] = safe_ratio(ask_size[:, 0], ask_size.sum(1))
    out["bid_depth_concentration"] = safe_ratio((bid_size * bid_size).sum(1), bid_size.sum(1) ** 2)
    out["ask_depth_concentration"] = safe_ratio((ask_size * ask_size).sum(1), ask_size.sum(1) ** 2)

    per_level = [level_ofi(bid_price[:, j], bid_size[:, j], ask_price[:, j], ask_size[:, j]) for j in range(OFI_LEVELS)]
    ofi_l1 = per_level[0]
    ofi_l5 = np.sum(per_level, axis=0)
    out["ofi_l1_event"] = ofi_l1
    out["ofi_l5_event"] = ofi_l5

    timestamps = book.timestamp_ns.to_numpy(np.int64)
    right = np.arange(len(book)) + 1
    cumulative_l1, cumulative_l5 = prefix_sum(ofi_l1), prefix_sum(ofi_l5)
    top_depth = bid_size[:, 0] + ask_size[:, 0]
    top5_depth = bid_size[:, :OFI_LEVELS].sum(1) + ask_size[:, :OFI_LEVELS].sum(1)
    for w in WINDOWS_MS:
        left = np.searchsorted(timestamps, timestamps - w * 1_000_000, side="right")
        out[f"ofi_l1_{w}ms"] = window_sum(cumulative_l1, left, right)
        out[f"ofi_l5_{w}ms"] = window_sum(cumulative_l5, left, right)
        out[f"normalized_ofi_{w}ms"] = safe_ratio(out[f"ofi_l1_{w}ms"], top_depth)
        out[f"normalized_ofi_l5_{w}ms"] = safe_ratio(out[f"ofi_l5_{w}ms"], top5_depth)
        out[f"ofi_intensity_{w}ms"] = out[f"ofi_l1_{w}ms"] / (w / 1000.0)
    return out
