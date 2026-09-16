"""Byte-level builders for synthetic NASDAQ ITCH 5.0 messages used by the tests."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

OPEN_NS = 34_200_000_000_000


def u(value: int, size: int) -> bytes:
    return value.to_bytes(size, "big")


def symbol(name: str) -> bytes:
    return name.ljust(8).encode()


def price(value: float) -> bytes:
    return u(int(round(value * 10_000)), 4)


def header(kind: str, timestamp: int = 1) -> bytes:
    return kind.encode() + u(1, 2) + u(2, 2) + u(timestamp, 6)


def add(
    reference: int = 1, side: str = "B", shares: int = 10, name: str = "AAPL", px: float = 100.0, timestamp: int = 1, kind: str = "A"
) -> bytes:
    tail = u(reference, 8) + side.encode() + u(shares, 4) + symbol(name) + price(px)
    return header(kind, timestamp) + tail + (b"MPID" if kind == "F" else b"")


def execute(reference: int = 1, shares: int = 4, timestamp: int = 1) -> bytes:
    return header("E", timestamp) + u(reference, 8) + u(shares, 4) + u(9, 8)


def cancel(reference: int = 1, shares: int = 4, timestamp: int = 1) -> bytes:
    return header("X", timestamp) + u(reference, 8) + u(shares, 4)


def delete(reference: int = 1, timestamp: int = 1) -> bytes:
    return header("D", timestamp) + u(reference, 8)


def replace(reference: int, new_reference: int, shares: int, px: float, timestamp: int = 1) -> bytes:
    return header("U", timestamp) + u(reference, 8) + u(new_reference, 8) + u(shares, 4) + price(px)


def directory(name: str, classification: str = "C", timestamp: int = 1) -> bytes:
    body = symbol(name) + b"QN" + u(100, 4) + b"N" + classification.encode() + b"Z " + b"PNN1N" + u(0, 4) + b"N"
    return header("R", timestamp) + body


def framed(*messages: bytes) -> bytes:
    return b"".join(struct.pack(">H", len(m)) + m for m in messages)


def write_gzip(path: Path, *messages: bytes) -> Path:
    with gzip.open(path, "wb") as handle:
        handle.write(framed(*messages))
    return path
