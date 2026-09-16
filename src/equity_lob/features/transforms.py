"""Deterministic train-only fill, winsorization, log compression and standardization of raw features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as pat

from equity_lob.config import CONFIG
from equity_lob.features.sampling import hash_mask

IDENTITY_COLUMNS = frozenset({"event_index", "timestamp_ns", "source_message_sequence", "sampling_weight"})
ABSOLUTE_PRICE_COLUMNS = frozenset({"midpoint", "microprice"})
META_COLUMNS = ("trading_date", "symbol", "segment_id", "row_id")
HEAVY_TAILED_MARKERS = (
    "count",
    "shares",
    "depth",
    "intensity",
    "age_ms",
    "latency_ms",
    "time_since",
    "inter_arrival",
    "spread_ticks",
    "slope",
)
SIGNED_MARKERS = ("signed_", "ofi_", "net_", "slope")
BATCH_ROWS = 32_768


def feature_order(path: Path) -> list[str]:
    schema = pq.read_schema(path)
    numeric = {f.name for f in schema if pat.is_integer(f.type) or pat.is_floating(f.type)}
    excluded = IDENTITY_COLUMNS | ABSOLUTE_PRICE_COLUMNS
    return [name for name in schema.names if name in numeric and name not in excluded]


def transform_kind(name: str) -> str:
    if not any(marker in name for marker in HEAVY_TAILED_MARKERS):
        return "identity"
    return "signed_log1p" if any(marker in name for marker in SIGNED_MARKERS) else "log1p_nonnegative"


def nonlinear(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "signed_log1p":
        return np.sign(values) * np.log1p(np.abs(values))
    if kind == "log1p_nonnegative":
        return np.log1p(np.maximum(values, 0.0))
    return values


def _clean(values: np.ndarray, spec: dict) -> np.ndarray:
    values = np.where(np.isfinite(values), values, spec["missing_fill"])
    return nonlinear(np.clip(values, spec["winsor_low"], spec["winsor_high"]), spec["nonlinear"])


def _quantile_spec(sample: np.ndarray, name: str) -> dict:
    if len(sample):
        fill, low, high = np.quantile(sample, [0.5, 0.001, 0.999]).tolist()
    else:
        fill = low = high = 0.0
    return {"missing_fill": float(fill), "winsor_low": float(low), "winsor_high": float(high), "nonlinear": transform_kind(name)}


def fit(files: list[Path], sample_modulus: int = CONFIG["features"]["transform_sample_modulus"]) -> dict:
    files = sorted(files)
    if not files:
        raise ValueError("no training files")
    columns = feature_order(files[0])
    samples: dict[str, list[np.ndarray]] = {c: [] for c in columns}
    rows = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["row_id", *columns], batch_size=BATCH_ROWS):
            frame = batch.to_pandas()
            take = hash_mask(frame.pop("row_id").astype(str).tolist(), sample_modulus)
            rows += len(frame)
            if take.any():
                for c in columns:
                    values = frame.loc[take, c].to_numpy(float)
                    samples[c].append(values[np.isfinite(values)])
    spec = {c: _quantile_spec(np.concatenate(samples[c]) if samples[c] else np.empty(0), c) for c in columns}

    sums = np.zeros(len(columns))
    squares = np.zeros(len(columns))
    count = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=BATCH_ROWS):
            frame = batch.to_pandas()
            matrix = np.empty((len(frame), len(columns)), dtype=np.float64)
            for j, c in enumerate(columns):
                matrix[:, j] = _clean(frame[c].to_numpy(float), spec[c])
            sums += matrix.sum(0)
            squares += np.square(matrix).sum(0)
            count += len(matrix)
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - np.square(mean), 0.0))
    zero_variance = std <= 1e-12
    std[zero_variance] = 1.0
    for c, m, s, z in zip(columns, mean, std, zero_variance):
        spec[c].update(mean=float(m), std=float(s), zero_variance=bool(z))
    return {
        "fit_dates": sorted({p.parts[-3] for p in files}),
        "rows": rows,
        "sample_modulus": sample_modulus,
        "feature_order": columns,
        "columns": spec,
    }


def apply_frame(frame: pd.DataFrame, stats: dict) -> pd.DataFrame:
    values = {}
    for c in stats["feature_order"]:
        spec = stats["columns"][c]
        values[c] = ((_clean(frame[c].to_numpy(float), spec) - spec["mean"]) / spec["std"]).astype("float32")
    meta = frame[[c for c in META_COLUMNS if c in frame]].reset_index(drop=True)
    return pd.concat([meta, pd.DataFrame(values)], axis=1)
