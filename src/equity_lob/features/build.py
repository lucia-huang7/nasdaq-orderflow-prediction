"""Date-resumable builder for per-symbol raw features, labels, sequence indices and transformed features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from equity_lob.config import CONFIG, SYMBOLS, TRAIN_DATES, path, run_dir
from equity_lob.features.book import static_features
from equity_lob.features.flow import rolling_flow
from equity_lob.features.labels import labels
from equity_lob.features.lifecycle import enrich_message_lifecycle
from equity_lob.features.sampling import SAMPLE_MODULUS, keep_id, row_id
from equity_lob.features.transforms import apply_frame, fit
from equity_lob.reconstruction.download import require_free_space
from equity_lob.storage import read_json, sha256_file, write_json

SEQUENCE_LENGTH: int = CONFIG["features"]["sequence_length"]
PRIMARY_LABEL = f"eligible_clock_{CONFIG['features']['primary_horizon_ms']}ms"
IDENTITY_COLUMNS = ["trading_date", "symbol", "segment_id", "event_index", "timestamp_ns", "source_message_sequence"]
PARTITION_FILES = ("raw_features.parquet", "labels.parquet", "sequence_index.parquet")


def partition_dir(date: str, symbol: str) -> Path:
    return path("features") / date / symbol


def statistics_path() -> Path:
    return run_dir() / "features" / "transform_statistics.json"


def _load_symbol(date: str, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = path("l2") / date
    book = pd.read_parquet(source / "top10_l2_mbp.parquet", filters=[("symbol", "==", symbol)])
    book = book.sort_values(["timestamp_ns", "source_message_sequence"], kind="stable").reset_index(drop=True)
    messages = pd.read_parquet(source / "messages.parquet", filters=[("symbol", "==", symbol)])
    messages = messages.sort_values(["timestamp_ns", "message_sequence"], kind="stable").reset_index(drop=True)
    return book, messages


def _sequence_index(book: pd.DataFrame, ids: np.ndarray, kept: np.ndarray, eligible: np.ndarray, date: str, symbol: str) -> pd.DataFrame:
    first = np.maximum(0, kept - (SEQUENCE_LENGTH - 1))
    event_index = book.event_index.to_numpy()
    return pd.DataFrame(
        {
            "row_id": ids[kept],
            "first_input_row_id": ids[first],
            "first_source_position": first,
            "endpoint_source_position": kept,
            "first_input_event_index": event_index[first],
            "endpoint_event_index": event_index[kept],
            "sequence_length": SEQUENCE_LENGTH,
            "symbol": symbol,
            "trading_date": date,
            "segment_id": book.segment_id.to_numpy()[kept],
            "endpoint_timestamp_ns": book.timestamp_ns.to_numpy()[kept],
            "sequence_eligible": kept >= SEQUENCE_LENGTH - 1,
            PRIMARY_LABEL: eligible[kept],
        }
    )


def build_partition(date: str, symbol: str) -> dict:
    output = partition_dir(date, symbol)
    manifest_path = output / "partition.json"
    if manifest_path.exists():
        return read_json(manifest_path)
    require_free_space(f"features {date} {symbol}")
    book, messages = _load_symbol(date, symbol)
    messages = enrich_message_lifecycle(messages)
    ids = np.array(
        [
            row_id(date, symbol, str(segment), int(event), int(timestamp), int(sequence))
            for segment, event, timestamp, sequence in zip(
                book.segment_id, book.event_index, book.timestamp_ns, book.source_message_sequence
            )
        ],
        dtype=object,
    )
    kept = np.flatnonzero(np.fromiter((keep_id(x) for x in ids), bool, len(ids)))
    static = static_features(book)
    flow = rolling_flow(book, messages)
    targets = labels(book)
    identity = book[IDENTITY_COLUMNS].copy()
    identity["row_id"] = ids
    identity["sampling_weight"] = SAMPLE_MODULUS

    def sampled(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.iloc[kept].reset_index(drop=True)

    eligible = targets[PRIMARY_LABEL].to_numpy()
    output.mkdir(parents=True, exist_ok=True)
    pd.concat([sampled(identity), sampled(static), sampled(flow)], axis=1).to_parquet(
        output / "raw_features.parquet", index=False, compression="zstd"
    )
    pd.concat([sampled(identity), sampled(targets)], axis=1).to_parquet(output / "labels.parquet", index=False, compression="zstd")
    _sequence_index(book, ids, kept, eligible, date, symbol).to_parquet(output / "sequence_index.parquet", index=False, compression="zstd")
    manifest = {
        "date": date,
        "symbol": symbol,
        "source_rows": len(book),
        "sampled_rows": len(kept),
        "primary_eligible_rows": int(eligible[kept].sum()),
        "sequence_endpoints": int(((kept >= SEQUENCE_LENGTH - 1) & eligible[kept]).sum()),
        "files": {name: {"bytes": (output / name).stat().st_size, "sha256": sha256_file(output / name)} for name in PARTITION_FILES},
    }
    write_json(manifest_path, manifest)
    return manifest


def fit_transforms() -> dict:
    files = [partition_dir(date, symbol) / "raw_features.parquet" for date in TRAIN_DATES for symbol in SYMBOLS]
    stats = fit(files)
    write_json(statistics_path(), stats)
    return stats


def transform_all(stats: dict) -> None:
    for raw in sorted(path("features").glob("*/*/raw_features.parquet")):
        target = raw.with_name("transformed_features.parquet")
        if not target.exists():
            apply_frame(pd.read_parquet(raw), stats).to_parquet(target, index=False, compression="zstd")


def run(dates: list[str], finalize_transforms: bool = False) -> list[dict]:
    manifests = []
    for date in dates:
        for symbol in SYMBOLS:
            print("features", date, symbol, flush=True)
            manifests.append(build_partition(date, symbol))
    if finalize_transforms:
        transform_all(fit_transforms())
    return manifests
