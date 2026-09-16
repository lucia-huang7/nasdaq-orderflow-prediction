"""Feature-family assignment used for model inputs, ablations and sequence-model flow inputs."""

from __future__ import annotations

from equity_lob.features.book import WINDOWS_MS

STATIC_BOOK = "STATIC_BOOK"
MESSAGE_FLOW = "MESSAGE_FLOW"
BOOK_OFI = "BOOK_OFI"
TIMING = "TIMING"
LIQUIDITY_DYNAMICS = "LIQUIDITY_DYNAMICS"
LIFECYCLE = "LIFECYCLE"
OPTIONAL = "OPTIONAL"
FAMILIES = (STATIC_BOOK, MESSAGE_FLOW, BOOK_OFI, TIMING, LIQUIDITY_DYNAMICS, LIFECYCLE, OPTIONAL)

OPTIONAL_MARKERS = ("partial_fill", "young_order", "replenishment_latency", "mean_realized_")
TIMING_MARKERS = ("inter_arrival", "burstiness", "time_since_last_execution", "last_execution_available")
LIQUIDITY_MARKERS = ("replenishment", "depletion", "depth_consumed")
LIFECYCLE_MARKERS = ("realized_", "_age_available", "partial_fill", "young_order")
OFI_PREFIXES = ("ofi_l1", "ofi_l5", "normalized_ofi_", "ofi_intensity")


def is_optional(name: str) -> bool:
    return any(marker in name for marker in OPTIONAL_MARKERS)


def family(name: str) -> str:
    if is_optional(name):
        return OPTIONAL
    if name.startswith(OFI_PREFIXES):
        return BOOK_OFI
    if any(marker in name for marker in TIMING_MARKERS):
        return TIMING
    if any(marker in name for marker in LIQUIDITY_MARKERS):
        return LIQUIDITY_DYNAMICS
    if any(marker in name for marker in LIFECYCLE_MARKERS):
        return LIFECYCLE
    if any(name.endswith(f"_{w}ms") for w in WINDOWS_MS):
        return MESSAGE_FLOW
    return STATIC_BOOK


def required_features(feature_order: list[str]) -> list[str]:
    return [name for name in feature_order if not is_optional(name)]


def feature_sets(required: list[str]) -> dict[str, list[str]]:
    mapping = {name: family(name) for name in required}
    sets = {
        "imbalance_only": [c for c in required if c in ("imbalance_1", "imbalance_5", "imbalance_10")],
        "static_book": [c for c in required if mapping[c] == STATIC_BOOK],
        "message_flow": [c for c in required if mapping[c] == MESSAGE_FLOW],
        "static_plus_message_flow": [c for c in required if mapping[c] in (STATIC_BOOK, MESSAGE_FLOW)],
        "full_required": list(required),
    }
    for removed in (BOOK_OFI, TIMING, LIQUIDITY_DYNAMICS, LIFECYCLE):
        sets[f"full_minus_{removed.lower()}"] = [c for c in required if mapping[c] != removed]
    return sets
