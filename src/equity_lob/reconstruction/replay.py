"""Full-market lifecycle scan, universe selection and selected-symbol Top-10 L2 replay."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from equity_lob.config import CLOSE_NS, DEPTH, OPEN_NS
from equity_lob.reconstruction.book import BOOK_TYPES, REDUCE_TYPES, LifecycleError, VisibleBook
from equity_lob.reconstruction.parser import iter_gzip
from equity_lob.storage import sha256_file

SEGMENT_ID = "REGULAR"

MESSAGE_COLUMNS = (
    "trading_date",
    "message_sequence",
    "message_type",
    "timestamp_ns",
    "stock_locate",
    "tracking_number",
    "symbol",
    "order_reference_number",
    "new_order_reference_number",
    "side",
    "shares",
    "price",
    "execution_price",
    "match_number",
    "raw_offset",
    "parser_version",
    "source_file_sha256",
)
INTEGER_MESSAGE_COLUMNS = frozenset(
    {
        "message_sequence",
        "timestamp_ns",
        "stock_locate",
        "tracking_number",
        "order_reference_number",
        "new_order_reference_number",
        "shares",
        "match_number",
        "raw_offset",
    }
)
FLOAT_MESSAGE_COLUMNS = frozenset({"price", "execution_price"})


def in_regular_session(timestamp_ns: int) -> bool:
    return OPEN_NS <= timestamp_ns < CLOSE_NS


class ParquetBatchWriter:
    def __init__(self, path: Path, batch_rows: int = 25_000) -> None:
        self.path = path
        self.batch_rows = batch_rows
        self.rows: list[dict] = []
        self.writer: pq.ParquetWriter | None = None

    def append(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.batch_rows:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        table = pa.Table.from_pylist(self.rows)
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        self.writer.write_table(table)
        self.rows = []

    def close(self) -> None:
        self.flush()
        if self.writer is not None:
            self.writer.close()

    def __enter__(self) -> ParquetBatchWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def scan(path: Path, date: str) -> dict:
    sha = sha256_file(path)
    message_types: Counter[str] = Counter()
    book_changes: Counter[str] = Counter()
    violations: Counter[str] = Counter()
    directory: dict[str, dict] = {}
    book = VisibleBook()
    for message in iter_gzip(path, date, sha):
        kind = message["message_type"]
        message_types[kind] += 1
        if kind == "R":
            directory[message["symbol"]] = message
        symbol = message.get("symbol")
        if symbol and kind in BOOK_TYPES and in_regular_session(message["timestamp_ns"]):
            book_changes[symbol] += 1
        try:
            book.apply(message)
        except LifecycleError as error:
            violations[str(error)] += 1
    common = [symbol for symbol, _ in book_changes.most_common() if directory.get(symbol, {}).get("issue_classification") == "C"]
    return {
        "date": date,
        "sha256": sha,
        "messages": sum(message_types.values()),
        "message_types": dict(sorted(message_types.items())),
        "directory_symbols": len(directory),
        "common_symbols": sorted(common),
        "regular_book_changes": dict(book_changes),
        "lifecycle_violations": dict(violations),
        "live_orders_end": len(book.orders),
        "closed_orders": book.closed_count,
        "broken_trades": book.broken_count,
    }


def select_universe(scans: dict[str, dict], ranking_date: str, size: int) -> dict:
    dates = list(scans)
    common = set(scans[dates[0]]["common_symbols"])
    for date in dates[1:]:
        common &= set(scans[date]["common_symbols"])
    eligible = [s for s in common if all(scans[d]["regular_book_changes"].get(s, 0) > 0 for d in dates)]
    ranking = scans[ranking_date]["regular_book_changes"]
    eligible.sort(key=lambda s: (-ranking.get(s, 0), s))
    symbols = eligible[:size]
    return {
        "symbols": symbols,
        "ranking_date": ranking_date,
        "common_ordinary_count": len(common),
        "eligible_count": len(eligible),
        "event_counts": {s: {d: scans[d]["regular_book_changes"][s] for d in dates} for s in symbols},
    }


class SelectedReplay:
    def __init__(self, symbols: Iterable[str], depth: int = DEPTH) -> None:
        self.selected = set(symbols)
        self.depth = depth
        self.book = VisibleBook()
        self.event_index = 0

    def run(self, messages: Iterable[dict]) -> Iterator[tuple[dict, bool, dict | None]]:
        for message in messages:
            kind = message["message_type"]
            symbol = message.get("symbol")
            if kind in REDUCE_TYPES:
                # The full-market scan validates references. During filtered
                # replay only live orders for the selected symbols are needed.
                order = self.book.orders.get(message["order_reference_number"])
                if order is None:
                    continue
                symbol = order.symbol
            if symbol not in self.selected:
                continue
            message["symbol"] = symbol
            changed = self.book.apply(message)
            snapshot = None
            if changed and in_regular_session(message["timestamp_ns"]):
                snapshot = self._snapshot(message, symbol)
            yield message, changed, snapshot

    def _snapshot(self, message: dict, symbol: str) -> dict:
        self.event_index += 1
        row = self.book.snapshot(symbol, self.depth)
        row.update(
            symbol=symbol,
            trading_date=message["trading_date"],
            segment_id=SEGMENT_ID,
            event_index=self.event_index,
            timestamp_ns=message["timestamp_ns"],
            source_message_sequence=message["message_sequence"],
        )
        return row


def _message_row(message: dict) -> dict:
    row = {}
    for key in MESSAGE_COLUMNS:
        if key in INTEGER_MESSAGE_COLUMNS:
            row[key] = message.get(key, -1)
        elif key in FLOAT_MESSAGE_COLUMNS:
            row[key] = message.get(key, float("nan"))
        else:
            row[key] = message.get(key, "")
    return row


def write_day(path: Path, date: str, sha: str, symbols: list[str], output: Path) -> dict:
    snapshots = locked = crossed = 0
    with (
        ParquetBatchWriter(output / "messages.parquet") as messages,
        ParquetBatchWriter(output / "lifecycle.parquet") as lifecycle,
        ParquetBatchWriter(output / "top10_l2_mbp.parquet") as top10,
    ):
        replay = SelectedReplay(symbols)
        for message, changed, snapshot in replay.run(iter_gzip(path, date, sha)):
            messages.append(_message_row(message))
            if changed:
                lifecycle.append(
                    {
                        "trading_date": date,
                        "message_sequence": message["message_sequence"],
                        "timestamp_ns": message["timestamp_ns"],
                        "symbol": message["symbol"],
                        "message_type": message["message_type"],
                        "order_reference_number": message.get("order_reference_number"),
                        "accepted": True,
                    }
                )
            if snapshot is not None:
                snapshot["table_semantics"] = "L3-derived Top-10 L2 MBP"
                snapshots += 1
                locked += int(snapshot["locked_book"])
                crossed += int(snapshot["crossed_book"])
                top10.append(snapshot)
    return {
        "date": date,
        "top10_rows": snapshots,
        "locked": locked,
        "crossed": crossed,
        "live_orders_end": len(replay.book.orders),
        "symbols": symbols,
    }
