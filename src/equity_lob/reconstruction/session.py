"""System-event and trading-state audit for ITCH management messages."""

from __future__ import annotations

from collections import Counter

MANAGEMENT_TYPES = frozenset({"S", "R", "H", "Y", "L", "V", "W", "K", "J", "h", "I", "N"})
SYSTEM_EVENT_ORDER = ("O", "S", "Q", "M", "E", "C")


def _is_forward_transition(previous: str | None, code: str) -> bool:
    if code not in SYSTEM_EVENT_ORDER:
        return False
    if previous in SYSTEM_EVENT_ORDER:
        return SYSTEM_EVENT_ORDER.index(code) > SYSTEM_EVENT_ORDER.index(previous)
    return True


class SessionAudit:
    def __init__(self) -> None:
        self.system = "BEFORE_MESSAGES"
        self.trading: dict[str, str] = {}
        self.operational: dict[tuple[str, str], str] = {}
        self.counts: Counter[str] = Counter()
        self.invalid: list[dict] = []

    def apply(self, message: dict) -> None:
        kind = message["message_type"]
        self.counts[kind] += 1
        if kind == "S":
            code = message["event_code"]
            previous = None if self.system == "BEFORE_MESSAGES" else self.system
            if not _is_forward_transition(previous, code):
                self.invalid.append({"sequence": message["message_sequence"], "type": "S", "old": previous, "new": code})
            self.system = code
        elif kind == "H":
            self.trading[message["symbol"]] = message["trading_state_code"]
        elif kind == "h":
            self.operational[(message["symbol"], message["market_code"])] = message["operational_halt_action_code"]

    def summary(self) -> dict:
        return {
            "system_final": self.system,
            "management_counts": dict(self.counts),
            "invalid_transitions": self.invalid,
            "trading_symbols": len(self.trading),
            "operational_keys": len(self.operational),
        }
