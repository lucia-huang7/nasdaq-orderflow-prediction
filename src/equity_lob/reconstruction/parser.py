"""Strict streaming parser for length-prefixed NASDAQ TotalView-ITCH 5.0 binary files."""

from __future__ import annotations

import gzip
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

PARSER_VERSION = "itch50-v1"

MESSAGE_LENGTHS = {
    "S": 12,
    "R": 39,
    "H": 25,
    "Y": 20,
    "L": 26,
    "V": 35,
    "W": 12,
    "K": 28,
    "J": 35,
    "h": 21,
    "A": 36,
    "F": 40,
    "E": 31,
    "C": 36,
    "X": 23,
    "D": 19,
    "U": 35,
    "P": 44,
    "Q": 40,
    "B": 19,
    "I": 50,
    "N": 20,
}

ENUMS = {
    "system_event": {
        "O": "start_of_messages",
        "S": "start_of_system_hours",
        "Q": "start_of_market_hours",
        "M": "end_of_market_hours",
        "E": "end_of_system_hours",
        "C": "end_of_messages",
    },
    "trading_state": {"H": "halted", "P": "paused", "Q": "quotation_only", "T": "trading"},
    "reg_sho": {"0": "no_price_test", "1": "price_test_restriction", "2": "restriction_remains"},
    "mwcb_status": {"1": "level_1", "2": "level_2", "3": "level_3"},
    "operational_halt": {"H": "halted", "T": "resumed"},
}


def _uint(raw: bytes) -> int:
    return int.from_bytes(raw, "big", signed=False)


def _alpha(raw: bytes) -> str:
    return raw.decode("ascii").rstrip()


def _char(raw: bytes) -> str:
    return chr(raw[0])


def _price4(raw: bytes) -> float:
    return _uint(raw) / 10_000.0


def _price8(raw: bytes) -> float:
    return _uint(raw) / 100_000_000.0


CONVERTERS: dict[str, Callable[[bytes], object]] = {
    "u": _uint,
    "a": _alpha,
    "c": _char,
    "p4": _price4,
    "p8": _price8,
}

ORDER_ADD = [
    ("order_reference_number", 11, 19, "u"),
    ("side", 19, 20, "c"),
    ("shares", 20, 24, "u"),
    ("symbol", 24, 32, "a"),
    ("price", 32, 36, "p4"),
]
ORDER_EXECUTED = [
    ("order_reference_number", 11, 19, "u"),
    ("shares", 19, 23, "u"),
    ("match_number", 23, 31, "u"),
]

LAYOUTS: dict[str, list[tuple[str, int, int, str]]] = {
    "S": [("event_code", 11, 12, "c")],
    "R": [
        ("symbol", 11, 19, "a"),
        ("market_category", 19, 20, "c"),
        ("financial_status", 20, 21, "c"),
        ("round_lot_size", 21, 25, "u"),
        ("round_lots_only", 25, 26, "c"),
        ("issue_classification", 26, 27, "c"),
        ("issue_subtype", 27, 29, "a"),
        ("authenticity", 29, 30, "c"),
        ("short_sale_threshold", 30, 31, "c"),
        ("ipo_flag", 31, 32, "c"),
        ("luld_tier", 32, 33, "c"),
        ("etp_flag", 33, 34, "c"),
        ("etp_leverage", 34, 38, "u"),
        ("inverse", 38, 39, "c"),
    ],
    "H": [
        ("symbol", 11, 19, "a"),
        ("trading_state_code", 19, 20, "c"),
        ("reserved", 20, 21, "c"),
        ("reason", 21, 25, "a"),
    ],
    "Y": [("symbol", 11, 19, "a"), ("reg_sho_action_code", 19, 20, "c")],
    "L": [
        ("mpid", 11, 15, "a"),
        ("symbol", 15, 23, "a"),
        ("primary_market_maker", 23, 24, "c"),
        ("market_maker_mode", 24, 25, "c"),
        ("market_participant_state", 25, 26, "c"),
    ],
    "V": [("level_1", 11, 19, "p8"), ("level_2", 19, 27, "p8"), ("level_3", 27, 35, "p8")],
    "W": [("breached_level_code", 11, 12, "c")],
    "K": [
        ("symbol", 11, 19, "a"),
        ("ipo_quotation_release_time", 19, 23, "u"),
        ("ipo_quotation_release_qualifier", 23, 24, "c"),
        ("ipo_price", 24, 28, "p4"),
    ],
    "J": [
        ("symbol", 11, 19, "a"),
        ("auction_collar_reference_price", 19, 23, "p4"),
        ("upper_auction_collar_price", 23, 27, "p4"),
        ("lower_auction_collar_price", 27, 31, "p4"),
        ("auction_collar_extension", 31, 35, "u"),
    ],
    "h": [
        ("symbol", 11, 19, "a"),
        ("market_code", 19, 20, "c"),
        ("operational_halt_action_code", 20, 21, "c"),
    ],
    "A": ORDER_ADD,
    "F": [*ORDER_ADD, ("attribution", 36, 40, "a")],
    "E": ORDER_EXECUTED,
    "C": [*ORDER_EXECUTED, ("printable", 31, 32, "c"), ("execution_price", 32, 36, "p4")],
    "X": [("order_reference_number", 11, 19, "u"), ("shares", 19, 23, "u")],
    "D": [("order_reference_number", 11, 19, "u")],
    "U": [
        ("order_reference_number", 11, 19, "u"),
        ("new_order_reference_number", 19, 27, "u"),
        ("shares", 27, 31, "u"),
        ("price", 31, 35, "p4"),
    ],
    "P": [*ORDER_ADD, ("match_number", 36, 44, "u")],
    "Q": [
        ("shares", 11, 19, "u"),
        ("symbol", 19, 27, "a"),
        ("price", 27, 31, "p4"),
        ("match_number", 31, 39, "u"),
        ("cross_type", 39, 40, "c"),
    ],
    "B": [("match_number", 11, 19, "u")],
    "I": [
        ("paired_shares", 11, 19, "u"),
        ("imbalance_shares", 19, 27, "u"),
        ("imbalance_direction", 27, 28, "c"),
        ("symbol", 28, 36, "a"),
        ("far_price", 36, 40, "p4"),
        ("near_price", 40, 44, "p4"),
        ("current_reference_price", 44, 48, "p4"),
        ("cross_type", 48, 49, "c"),
        ("price_variation_indicator", 49, 50, "c"),
    ],
    "N": [("symbol", 11, 19, "a"), ("retail_interest_indicator", 19, 20, "c")],
}

DESCRIBED_CODES = {
    "S": ("event_code", "event_description", "system_event"),
    "H": ("trading_state_code", "trading_state_description", "trading_state"),
    "Y": ("reg_sho_action_code", "reg_sho_action_description", "reg_sho"),
    "W": ("breached_level_code", "breached_level_description", "mwcb_status"),
    "h": ("operational_halt_action_code", "operational_halt_action_description", "operational_halt"),
}

_COMPILED = {kind: [(name, slice(start, end), CONVERTERS[conv]) for name, start, end, conv in fields] for kind, fields in LAYOUTS.items()}


def parse_message(body: bytes, *, sequence: int, offset: int, trading_date: str, source_sha256: str = "") -> dict:
    if not body:
        raise ValueError("empty ITCH message")
    kind = chr(body[0])
    expected = MESSAGE_LENGTHS.get(kind)
    if expected is None:
        raise KeyError(f"unknown ITCH message type {kind!r}")
    if len(body) != expected:
        raise ValueError(f"invalid {kind} length {len(body)}; expected {expected}")
    record = {
        "trading_date": trading_date,
        "message_sequence": sequence,
        "message_type": kind,
        "stock_locate": _uint(body[1:3]),
        "tracking_number": _uint(body[3:5]),
        "timestamp_ns": _uint(body[5:11]),
        "raw_offset": offset,
        "parser_version": PARSER_VERSION,
        "source_file_sha256": source_sha256,
    }
    for name, window, convert in _COMPILED[kind]:
        record[name] = convert(body[window])
    if kind in DESCRIBED_CODES:
        code_field, description_field, group = DESCRIBED_CODES[kind]
        record[description_field] = ENUMS[group].get(record[code_field], "UNKNOWN")
    return record


def iter_messages(stream: BinaryIO, trading_date: str, source_sha256: str = "") -> Iterator[dict]:
    sequence = 0
    offset = 0
    while True:
        prefix = stream.read(2)
        if not prefix:
            return
        if len(prefix) != 2:
            raise EOFError(f"truncated length prefix at {offset}")
        size = struct.unpack(">H", prefix)[0]
        body = stream.read(size)
        if len(body) != size:
            raise EOFError(f"truncated message at {offset}: {len(body)}/{size}")
        sequence += 1
        yield parse_message(body, sequence=sequence, offset=offset, trading_date=trading_date, source_sha256=source_sha256)
        offset += 2 + size


def iter_gzip(path: Path, trading_date: str, source_sha256: str = "") -> Iterator[dict]:
    with gzip.open(path, "rb") as stream:
        yield from iter_messages(stream, trading_date, source_sha256)
