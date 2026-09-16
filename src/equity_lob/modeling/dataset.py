"""Memory-mapped per-date model matrices with chronological roles and locked-date rejection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from equity_lob.config import CONFIG, SYMBOLS, TRAIN_DATES, require_unlocked, run_dir
from equity_lob.features.build import PRIMARY_LABEL, partition_dir, statistics_path
from equity_lob.features.families import required_features
from equity_lob.features.sampling import hash_mask
from equity_lob.storage import read_json

HORIZON = CONFIG["features"]["primary_horizon_ms"]
DIRECTION_LABEL = f"label_direction_{HORIZON}ms"
MARKOUT_LABEL = f"label_mid_{HORIZON}ms"
BASE, EARLY_STOP, CALIBRATION = 0, 1, 2
CALIBRATION_DATE = TRAIN_DATES[-1]


def cpu_dir() -> Path:
    return run_dir() / "cpu"


def model_features() -> list[str]:
    return required_features(read_json(statistics_path())["feature_order"])


def _roles(n: int, date: str) -> np.ndarray:
    role = np.full(n, BASE, dtype="int8")
    if date == CALIBRATION_DATE:
        split = CONFIG["cpu_models"]["final_split"]
        base_end = int(n * split["early_stop_start"])
        stop_end = int(n * split["calibration_start"])
        role[base_end:stop_end] = EARLY_STOP
        role[stop_end:] = CALIBRATION
    return role


def _symbol_frame(date: str, symbol: str, columns: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    base = partition_dir(date, symbol)
    features = pd.read_parquet(base / "transformed_features.parquet", columns=["row_id", *columns])
    targets = pd.read_parquet(base / "labels.parquet", columns=["row_id", "timestamp_ns", DIRECTION_LABEL, MARKOUT_LABEL, PRIMARY_LABEL])
    sequences = pd.read_parquet(base / "sequence_index.parquet", columns=["row_id", "sequence_eligible"])
    if not (features.row_id.equals(targets.row_id) and features.row_id.equals(sequences.row_id)):
        raise RuntimeError(f"endpoint row IDs are misaligned for {date} {symbol}")
    keep = targets[PRIMARY_LABEL].to_numpy(bool) & sequences.sequence_eligible.to_numpy(bool)
    matrix = features.loc[keep, columns].to_numpy(dtype="float32", copy=False)
    if not np.isfinite(matrix).all():
        raise RuntimeError(f"nonfinite transformed input for {date} {symbol}")
    meta = pd.DataFrame(
        {
            "row_id": targets.loc[keep, "row_id"].to_numpy(),
            "date": date,
            "symbol": symbol,
            "symbol_code": SYMBOLS.index(symbol),
            "timestamp_ns": targets.loc[keep, "timestamp_ns"].to_numpy("int64"),
            "y": targets.loc[keep, DIRECTION_LABEL].to_numpy("int8"),
            "markout": targets.loc[keep, MARKOUT_LABEL].to_numpy("float32"),
            "role": _roles(int(keep.sum()), date),
        }
    )
    return matrix, meta


def build_cache(date: str, allow_development: bool = False) -> tuple[Path, Path]:
    require_unlocked(date, allow_development)
    cache = cpu_dir() / "cache"
    matrix_path, meta_path = cache / f"{date}_X.npy", cache / f"{date}_meta.parquet"
    if matrix_path.exists() and meta_path.exists():
        return matrix_path, meta_path
    columns = model_features()
    rows = sum(read_json(partition_dir(date, s) / "partition.json")["sequence_endpoints"] for s in SYMBOLS)
    cache.mkdir(parents=True, exist_ok=True)
    matrix = open_memmap(matrix_path, mode="w+", dtype="float32", shape=(rows, len(columns)))
    metas = []
    position = 0
    for symbol in SYMBOLS:
        values, meta = _symbol_frame(date, symbol, columns)
        matrix[position : position + len(values)] = values
        metas.append(meta)
        position += len(values)
    if position != rows:
        raise RuntimeError(f"eligible endpoint count {position} differs from partition manifests {rows}")
    matrix.flush()
    pd.concat(metas, ignore_index=True).to_parquet(meta_path, index=False, compression="zstd")
    return matrix_path, meta_path


def load_cache(date: str, allow_development: bool = False) -> tuple[np.ndarray, pd.DataFrame]:
    matrix_path, meta_path = build_cache(date, allow_development)
    return np.load(matrix_path, mmap_mode="r"), pd.read_parquet(meta_path)


def tuning_mask(meta: pd.DataFrame) -> np.ndarray:
    return hash_mask(meta.row_id.tolist(), CONFIG["cpu_models"]["tuning_modulus"])
