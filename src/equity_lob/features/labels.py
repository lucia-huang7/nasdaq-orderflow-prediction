"""Clock-time and event-time midprice targets aligned to the last book state at or before each horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_lob.config import CLOSE_NS, CONFIG, DIRECTION_RULE, TICK
from equity_lob.features.book import safe_ratio

CLOCK_HORIZONS_MS: tuple[int, ...] = tuple(CONFIG["features"]["clock_horizons_ms"])
EVENT_HORIZONS: tuple[int, ...] = tuple(CONFIG["features"]["event_horizons"])
DOWN, STATIONARY, UP, INELIGIBLE = 0, 1, 2, -1


def labels(book: pd.DataFrame, *, direction_rule: str = DIRECTION_RULE) -> pd.DataFrame:
    timestamps = book.timestamp_ns.to_numpy(np.int64)
    mid = book.midpoint.to_numpy(float)
    micro = book.microprice.to_numpy(float)
    spread = book.spread.to_numpy(float)
    if direction_rule == "itch_units":
        # ITCH prices have four decimals. A midpoint can be halfway between
        # adjacent price units. Subtract on that grid to preserve exact ties.
        levels = np.rint(mid * 20_000)
        threshold = round(TICK * 10_000)
    elif direction_rule == "legacy_float":
        levels, threshold = mid, TICK / 2
    else:
        raise ValueError(f"unknown direction rule: {direction_rule}")
    out = pd.DataFrame(index=book.index)
    for h in CLOCK_HORIZONS_MS:
        target = timestamps + h * 1_000_000
        future = np.searchsorted(timestamps, target, side="right") - 1
        eligible = (target < CLOSE_NS) & (future >= 0)
        future = np.clip(future, 0, len(timestamps) - 1)
        delta = mid[future] - mid
        move = levels[future] - levels
        if direction_rule == "itch_units":
            eligible &= np.isfinite(move)
        direction = np.where(move >= threshold, UP, np.where(move <= -threshold, DOWN, STATIONARY))
        out[f"label_mid_{h}ms"] = np.where(eligible, safe_ratio(delta, spread), np.nan)
        out[f"label_microprice_{h}ms"] = np.where(eligible, safe_ratio(micro[future] - micro, spread), np.nan)
        out[f"label_direction_{h}ms"] = np.where(eligible, direction, INELIGIBLE).astype("int8")
        out[f"eligible_clock_{h}ms"] = eligible
    for h in EVENT_HORIZONS:
        future = np.arange(len(timestamps)) + h
        eligible = future < len(timestamps)
        future = np.minimum(future, len(timestamps) - 1)
        out[f"label_event_{h}"] = np.where(eligible, safe_ratio(mid[future] - mid, spread), np.nan)
        out[f"eligible_event_{h}"] = eligible
    return out
