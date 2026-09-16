"""Sequence shards and a dataset that slices continuous 100-state L2 windows ending at sampled endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import Dataset

from equity_lob.config import BLOCK_NS, CONFIG, DEPTH, DEVELOPMENT_DATE, OPEN_NS, SYMBOLS, TICK, TRAIN_DATES, path, require_unlocked
from equity_lob.features.build import PRIMARY_LABEL, partition_dir, statistics_path
from equity_lob.features.families import MESSAGE_FLOW, STATIC_BOOK, family, required_features
from equity_lob.modeling.dataset import DIRECTION_LABEL
from equity_lob.storage import read_json, write_json

SEQUENCE_LENGTH: int = CONFIG["features"]["sequence_length"]
BOOK_COLUMNS = [f"{side}_{kind}_{i}" for side in ("bid", "ask") for i in range(1, DEPTH + 1) for kind in ("price", "size")]
SIZE_COLUMNS = [f"{side}_size_{i}" for side in ("bid", "ask") for i in range(1, DEPTH + 1)]
SHARD_DATES = (*TRAIN_DATES, DEVELOPMENT_DATE)
NOT_A_CONTROL_DATE, DEVELOPMENT_ROLE = -1, 3


def flow_columns() -> list[str]:
    required = required_features(read_json(statistics_path())["feature_order"])
    return [c for c in required if family(c) in (STATIC_BOOK, MESSAGE_FLOW)]


def split_roles(frame: pd.DataFrame, parts: tuple[float, ...] | None = None) -> np.ndarray:
    split = CONFIG["sequence_models"]["control_split"]
    parts = parts or (split["early_stop"], split["calibration"], split["validation"])
    if abs(sum(parts) - 1) > 1e-9:
        raise ValueError("split fractions must sum to one")
    out = np.empty(len(frame), dtype="int8")
    for _, index in frame.groupby(["symbol", "trading_date", "segment_id"], sort=False).groups.items():
        ordered = frame.loc[index].sort_values(["timestamp_ns", "source_message_sequence", "event_index"]).index.to_numpy()
        first = int(len(ordered) * parts[0])
        second = first + int(len(ordered) * parts[1])
        out[ordered[:first]] = 0
        out[ordered[first:second]] = 1
        out[ordered[second:]] = 2
    return out


def book_matrix(book: pd.DataFrame, normalization: dict) -> np.ndarray:
    mid = ((book.bid_price_1 + book.ask_price_1) / 2).to_numpy("float32")
    out = np.empty((len(book), len(BOOK_COLUMNS)), dtype="float32")
    for j, column in enumerate(BOOK_COLUMNS):
        values = book[column].to_numpy("float32")
        if "_price_" in column:
            out[:, j] = (values - mid) / TICK
        else:
            k = SIZE_COLUMNS.index(column)
            out[:, j] = (np.log1p(values) - normalization["size_mean"][k]) / normalization["size_std"][k]
    return np.nan_to_num(out, nan=0.0)


class PartitionDataset(Dataset):
    def __init__(self, root: Path, date: str, symbol: str, normalization: dict, role: int | None = None, include_flow: bool = True) -> None:
        require_unlocked(date, allow_development=True)
        base = Path(root) / date / symbol
        self.book = book_matrix(pd.read_parquet(base / "book.parquet"), normalization)
        endpoints = pd.read_parquet(base / "endpoints.parquet").reset_index(drop=True)
        if role is not None:
            endpoints = endpoints[endpoints.role == role].reset_index(drop=True)
        self.ep = endpoints
        self.flow = np.load(base / "flow.npy", mmap_mode="r") if include_flow else None
        self.positions = endpoints.endpoint_source_position.to_numpy("int64")
        if len(endpoints) and (self.positions.min() < SEQUENCE_LENGTH - 1 or self.positions.max() >= len(self.book)):
            raise ValueError("invalid sequence position")

    def __len__(self) -> int:
        return len(self.ep)

    def __getitem__(self, i: int):
        end = int(self.positions[i]) + 1
        window = torch.from_numpy(np.array(self.book[end - SEQUENCE_LENGTH : end], copy=True))
        row = self.ep.iloc[i]
        flow = torch.from_numpy(np.array(self.flow[int(row.flow_row)], copy=True)) if self.flow is not None else torch.empty(0)
        return window, flow, torch.tensor(int(row.label), dtype=torch.long), row.row_id, row.symbol, row.trading_date, int(row.block_id)


def _split_book(date: str, shards: Path, accumulate: bool, sums: np.ndarray, squares: np.ndarray) -> int:
    source = path("l2") / date / "top10_l2_mbp.parquet"
    columns = [*BOOK_COLUMNS, "symbol", "trading_date", "segment_id", "event_index", "timestamp_ns", "source_message_sequence"]
    writers: dict[str, pq.ParquetWriter] = {}
    count = 0
    try:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=131_072, columns=columns):
            table = pa.Table.from_batches([batch])
            for symbol in SYMBOLS:
                subset = table.filter(pc.equal(table["symbol"], symbol))
                if not len(subset):
                    continue
                if symbol not in writers:
                    target = shards / date / symbol
                    target.mkdir(parents=True, exist_ok=True)
                    writers[symbol] = pq.ParquetWriter(target / "book.parquet", subset.schema, compression="zstd")
                writers[symbol].write_table(subset)
                if accumulate:
                    sizes = np.log1p(subset.select(SIZE_COLUMNS).to_pandas().to_numpy(dtype="float64"))
                    sums += sizes.sum(0)
                    squares += (sizes * sizes).sum(0)
                    count += len(sizes)
    finally:
        for writer in writers.values():
            writer.close()
    return count


def _endpoints(date: str, symbol: str, flows: list[str], shards: Path) -> None:
    base = partition_dir(date, symbol)
    index = pd.read_parquet(base / "sequence_index.parquet")
    targets = pd.read_parquet(base / "labels.parquet")
    if not index.row_id.equals(targets.row_id):
        raise ValueError(f"row IDs are misaligned for {date} {symbol}")
    keep = index.sequence_eligible.to_numpy(bool) & index[PRIMARY_LABEL].to_numpy(bool)
    index = index.loc[keep].reset_index(drop=True)
    targets = targets.loc[keep].reset_index(drop=True)
    features = pd.read_parquet(base / "transformed_features.parquet", columns=["row_id", *flows]).loc[keep].reset_index(drop=True)
    if not (index.row_id.equals(targets.row_id) and index.row_id.equals(features.row_id)):
        raise ValueError(f"flow row IDs are misaligned for {date} {symbol}")
    flow = open_memmap(shards / date / symbol / "flow.npy", mode="w+", dtype="float32", shape=(len(features), len(flows)))
    flow[:] = features[flows].to_numpy("float32")
    flow.flush()
    endpoints = pd.DataFrame(
        {
            "row_id": index.row_id,
            "symbol": symbol,
            "trading_date": date,
            "segment_id": index.segment_id,
            "event_index": index.endpoint_event_index,
            "timestamp_ns": index.endpoint_timestamp_ns,
            "source_message_sequence": targets.source_message_sequence,
            "endpoint_source_position": index.endpoint_source_position,
            "first_source_position": index.first_source_position,
            "label": targets[DIRECTION_LABEL],
            "flow_row": np.arange(len(index)),
            "block_id": ((index.endpoint_timestamp_ns - OPEN_NS) // BLOCK_NS).astype("int16"),
        }
    )
    if date in TRAIN_DATES[1:]:
        endpoints["role"] = split_roles(endpoints)
    else:
        endpoints["role"] = NOT_A_CONTROL_DATE if date == TRAIN_DATES[0] else DEVELOPMENT_ROLE
    endpoints.to_parquet(shards / date / symbol / "endpoints.parquet", index=False, compression="zstd")


def build_shards() -> dict:
    shards = path("sequence_shards")
    flows = flow_columns()
    sums, squares, count = np.zeros(len(SIZE_COLUMNS)), np.zeros(len(SIZE_COLUMNS)), 0
    for date in SHARD_DATES:
        print("shards", date, flush=True)
        count += _split_book(date, shards, date in TRAIN_DATES, sums, squares)
        for symbol in SYMBOLS:
            _endpoints(date, symbol, flows, shards)
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean * mean, 1e-8))
    normalization = {
        "fit_dates": list(TRAIN_DATES),
        "size_transform": "log1p then train-only standardization",
        "price_transform": "midpoint-relative price divided by tick size",
        "size_mean": mean.tolist(),
        "size_std": std.tolist(),
        "rows": count,
    }
    write_json(shards / "normalization.json", normalization)
    write_json(
        shards / "feature_order.json",
        {"book": BOOK_COLUMNS, "flow": flows, "book_shape": [SEQUENCE_LENGTH, len(BOOK_COLUMNS)], "flow_shape": [len(flows)]},
    )
    return normalization
