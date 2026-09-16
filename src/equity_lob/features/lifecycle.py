"""Causal per-message order lifecycle attributes such as passive side, realized age and replenishment."""

from __future__ import annotations

import numpy as np
import pandas as pd

ADD_TYPES = ("A", "F")
REDUCE_TYPES = ("E", "C", "X", "D", "U")
FULL_REMOVAL_TYPES = ("D", "U")
UNKNOWN_ORDER = ("", np.nan, 0)


class LifecycleTracker:
    def __init__(self) -> None:
        self.orders: dict[int, tuple[str, float, int, int]] = {}
        self.deficit: dict[tuple[str, float], int] = {}
        self.deficit_start: dict[tuple[str, float], int] = {}

    def _replenish(self, key: tuple[str, float], shares: int, timestamp: int) -> tuple[int, float]:
        outstanding = self.deficit.get(key, 0)
        replenished = min(shares, outstanding)
        latency = (timestamp - self.deficit_start[key]) / 1e6 if replenished and key in self.deficit_start else np.nan
        self.deficit[key] = max(0, outstanding - replenished)
        return replenished, latency

    def _deplete(self, key: tuple[str, float], shares: int, timestamp: int) -> None:
        outstanding = self.deficit.get(key, 0)
        self.deficit[key] = outstanding + shares
        if outstanding == 0:
            self.deficit_start[key] = timestamp

    def add(self, reference: int, side: str, price: float, shares: int, timestamp: int) -> tuple:
        replenished, latency = self._replenish((side, price), shares, timestamp)
        self.orders[reference] = (side, price, shares, timestamp)
        return side, price, shares, shares, np.nan, np.nan, replenished, latency

    def reduce(self, kind: str, message, timestamp: int) -> tuple:
        reference = int(message.order_reference_number)
        side, price, resting, born = self.orders.get(reference, (*UNKNOWN_ORDER, timestamp))
        removed = resting if kind in FULL_REMOVAL_TYPES else max(0, int(message.shares))
        remaining = max(0, resting - removed)
        age = (timestamp - born) / 1e6
        fill_ratio = removed / resting if resting else np.nan
        self._deplete((side, price), removed, timestamp)
        replenished, latency, added = 0, np.nan, 0
        if kind == "U":
            new_price = float(message.price)
            added = int(message.shares)
            replenished, latency = self._replenish((side, new_price), added, timestamp)
            self.orders[int(message.new_order_reference_number)] = (side, new_price, added, timestamp)
        if kind in FULL_REMOVAL_TYPES or remaining == 0:
            self.orders.pop(reference, None)
        else:
            self.orders[reference] = (side, price, remaining, born)
        return side, price, removed, added, age, fill_ratio, replenished, latency

    def other(self, message) -> tuple:
        side = getattr(message, "side", "") or ""
        price = float(getattr(message, "price", np.nan))
        return side, price, max(0, int(message.shares)), 0, np.nan, np.nan, 0, np.nan


LIFECYCLE_COLUMNS = (
    "passive_side",
    "passive_price",
    "effective_shares",
    "replace_added_shares",
    "realized_age_ms",
    "partial_fill_ratio",
    "replenishment_shares",
    "replenishment_latency_ms",
)


def enrich_message_lifecycle(messages: pd.DataFrame) -> pd.DataFrame:
    tracker = LifecycleTracker()
    rows = []
    for message in messages.itertuples(index=False):
        kind = message.message_type
        timestamp = int(message.timestamp_ns)
        if kind in ADD_TYPES:
            side = getattr(message, "side", "") or ""
            rows.append(tracker.add(int(message.order_reference_number), side, float(message.price), int(message.shares), timestamp))
        elif kind in REDUCE_TYPES:
            rows.append(tracker.reduce(kind, message, timestamp))
        else:
            rows.append(tracker.other(message))
    columns = list(zip(*rows)) if rows else [[] for _ in LIFECYCLE_COLUMNS]
    out = messages.copy()
    for name, values in zip(LIFECYCLE_COLUMNS, columns):
        out[name] = list(values)
    return out
