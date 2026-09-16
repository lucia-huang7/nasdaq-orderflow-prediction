"""Canonical binary fingerprints that compare stored L2 tables against a fresh raw-message replay."""

from __future__ import annotations

import hashlib
import struct
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow.parquet as pq

from equity_lob.config import DEPTH
from equity_lob.reconstruction.parser import iter_gzip
from equity_lob.reconstruction.replay import SelectedReplay
from equity_lob.reconstruction.session import MANAGEMENT_TYPES, SessionAudit

CANONICAL_VERSION = b"phase6a-l2-canonical-v1\0"
NULL_INTEGER = -(1 << 63)
IDENTITY_FIELDS = ("trading_date", "symbol", "segment_id", "event_index", "timestamp_ns", "source_message_sequence")
STRING_FIELDS = frozenset({"trading_date", "symbol", "segment_id"})
FLAG_FIELDS = ("locked_book", "crossed_book")
BOOK_FIELDS = tuple(f"{side}_{kind}_{level}" for side in ("bid", "ask") for level in range(1, DEPTH + 1) for kind in ("price", "size"))
CANONICAL_FIELDS = (*IDENTITY_FIELDS, *BOOK_FIELDS, *FLAG_FIELDS)
COMPARED_KEYS = ("rows", "global_hash", "symbol_rows", "symbol_hashes", "chunk_hashes", "first_row_id", "last_row_id")


def _integer(value: object) -> int:
    if value is None:
        return NULL_INTEGER
    if isinstance(value, float):
        units = round(value * 10_000)
        if abs(value - units / 10_000) > 1e-9:
            raise ValueError("non-integral price unit")
        return units
    return int(value)


def encode(row: dict) -> bytes:
    out = bytearray(CANONICAL_VERSION)
    for key in CANONICAL_FIELDS:
        value = row[key]
        if key in STRING_FIELDS:
            raw = value.encode("utf-8")
            out += struct.pack(">H", len(raw)) + raw
        elif key in FLAG_FIELDS:
            out += bytes([bool(value)])
        else:
            out += struct.pack(">q", _integer(value))
    return bytes(out)


class Fingerprinter:
    def __init__(self, chunk_rows: int = 100_000) -> None:
        self.chunk_rows = chunk_rows
        self.global_hash = hashlib.sha256()
        self.symbol_hashes: dict[str, hashlib._Hash] = {}
        self.symbol_rows: Counter[str] = Counter()
        self.chunk_hashes: list[str] = []
        self.chunk = hashlib.sha256()
        self.rows = 0
        self.first_row_id: list | None = None
        self.last_row_id: list | None = None

    def add(self, row: dict) -> None:
        row_hash = hashlib.sha256(encode(row)).digest()
        symbol = row["symbol"]
        self.global_hash.update(row_hash)
        self.symbol_hashes.setdefault(symbol, hashlib.sha256()).update(row_hash)
        self.symbol_rows[symbol] += 1
        self.chunk.update(row_hash)
        self.rows += 1
        identity = [row[key] for key in IDENTITY_FIELDS]
        self.first_row_id = self.first_row_id or identity
        self.last_row_id = identity
        if self.rows % self.chunk_rows == 0:
            self.chunk_hashes.append(self.chunk.hexdigest())
            self.chunk = hashlib.sha256()

    def finish(self) -> dict:
        if self.rows % self.chunk_rows:
            self.chunk_hashes.append(self.chunk.hexdigest())
        return {
            "canonical_version": CANONICAL_VERSION[:-1].decode(),
            "rows": self.rows,
            "global_hash": self.global_hash.hexdigest(),
            "symbol_rows": dict(self.symbol_rows),
            "symbol_hashes": {k: v.hexdigest() for k, v in sorted(self.symbol_hashes.items())},
            "chunk_size": self.chunk_rows,
            "chunk_hashes": self.chunk_hashes,
            "first_row_id": self.first_row_id,
            "last_row_id": self.last_row_id,
        }


def fingerprint_parquet(path: Path) -> dict:
    fingerprint = Fingerprinter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=list(CANONICAL_FIELDS)):
        for row in batch.to_pylist():
            fingerprint.add(row)
    return fingerprint.finish()


def _audited(messages: Iterable[dict], counts: Counter[str], session: SessionAudit) -> Iterator[dict]:
    for message in messages:
        counts[message["message_type"]] += 1
        if message["message_type"] in MANAGEMENT_TYPES:
            session.apply(message)
        yield message


def fingerprint_replay(raw: Path, date: str, sha: str, symbols: list[str]) -> dict:
    fingerprint = Fingerprinter()
    counts: Counter[str] = Counter()
    session = SessionAudit()
    replay = SelectedReplay(symbols)
    for _, _, snapshot in replay.run(_audited(iter_gzip(raw, date, sha), counts, session)):
        if snapshot is not None:
            fingerprint.add(snapshot)
    result = fingerprint.finish()
    result.update(message_types=dict(counts), session=session.summary(), live_orders_end=len(replay.book.orders))
    return result


def compare(stored: dict, replayed: dict) -> dict[str, bool]:
    return {key: stored[key] == replayed[key] for key in COMPARED_KEYS}
