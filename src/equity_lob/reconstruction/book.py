"""Visible-order lifecycle replay and L3-derived top-of-book market-by-price snapshots."""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass

ADD_TYPES = frozenset({"A", "F"})
REDUCE_TYPES = frozenset({"E", "C", "X", "D", "U"})
TRADE_TYPES = frozenset({"P", "Q"})
BOOK_TYPES = ADD_TYPES | REDUCE_TYPES


@dataclass(slots=True)
class Order:
    symbol: str
    side: str
    price: float
    shares: int
    timestamp_ns: int


class LifecycleError(ValueError):
    pass


class VisibleBook:
    def __init__(self) -> None:
        self.orders: dict[int, Order] = {}
        self.levels: defaultdict[str, dict[str, defaultdict[float, int]]] = defaultdict(
            lambda: {"B": defaultdict(int), "S": defaultdict(int)}
        )
        self.closed_count = 0
        self.trade_count = 0
        self.broken_count = 0

    def _change_level(self, order: Order, delta: int) -> None:
        levels = self.levels[order.symbol][order.side]
        levels[order.price] += delta
        if levels[order.price] < 0:
            raise LifecycleError("negative price-level quantity")
        if levels[order.price] == 0:
            del levels[order.price]

    def _add(self, reference: int, order: Order) -> None:
        if reference in self.orders:
            raise LifecycleError("duplicate live order reference")
        if order.shares <= 0:
            raise LifecycleError("nonpositive add")
        self.orders[reference] = order
        self._change_level(order, order.shares)

    def apply(self, message: dict) -> bool:
        kind = message["message_type"]
        if kind in TRADE_TYPES:
            self.trade_count += 1
            return False
        if kind == "B":
            self.broken_count += 1
            return False
        if kind in ADD_TYPES:
            order = Order(message["symbol"], message["side"], message["price"], message["shares"], message["timestamp_ns"])
            self._add(message["order_reference_number"], order)
            return True
        if kind not in REDUCE_TYPES:
            return False
        reference = message["order_reference_number"]
        order = self.orders.get(reference)
        if order is None:
            raise LifecycleError("unknown order reference")
        quantity = order.shares if kind in ("D", "U") else message["shares"]
        if quantity <= 0 or quantity > order.shares:
            raise LifecycleError("over-reduction")
        if kind == "U":
            # A rejected replacement must leave both the order and its level intact.
            new_reference = message["new_order_reference_number"]
            if new_reference in self.orders:
                raise LifecycleError("replace reference collision")
            replacement = Order(order.symbol, order.side, message["price"], message["shares"], message["timestamp_ns"])
            if replacement.shares <= 0:
                raise LifecycleError("nonpositive replace")
        self._change_level(order, -quantity)
        order.shares -= quantity
        if kind == "U":
            del self.orders[reference]
            self.closed_count += 1
            self.orders[new_reference] = replacement
            self._change_level(replacement, replacement.shares)
        elif order.shares == 0:
            del self.orders[reference]
            self.closed_count += 1
        return True

    def snapshot(self, symbol: str, depth: int = 10) -> dict:
        sides = self.levels[symbol]
        bids = heapq.nlargest(depth, sides["B"].items())
        asks = heapq.nsmallest(depth, sides["S"].items())
        row: dict = {}
        for name, levels in (("bid", bids), ("ask", asks)):
            for i in range(depth):
                price, size = levels[i] if i < len(levels) else (None, 0)
                row[f"{name}_price_{i + 1}"] = price
                row[f"{name}_size_{i + 1}"] = size
        best_bid, bid_size = bids[0] if bids else (None, 0)
        best_ask, ask_size = asks[0] if asks else (None, 0)
        row.update(
            best_bid=best_bid,
            best_ask=best_ask,
            locked_book=False,
            crossed_book=False,
            midpoint=None,
            spread=None,
            microprice=None,
        )
        if best_bid is not None and best_ask is not None:
            row["spread"] = best_ask - best_bid
            row["midpoint"] = (best_ask + best_bid) / 2
            depth_sum = bid_size + ask_size
            row["microprice"] = (best_ask * bid_size + best_bid * ask_size) / depth_sum if depth_sum else None
            row["locked_book"] = row["spread"] == 0
            row["crossed_book"] = row["spread"] < 0
        return row
