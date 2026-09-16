"""Stable endpoint identifiers and label-independent hash sampling."""

from __future__ import annotations

import hashlib

import numpy as np

from equity_lob.config import CONFIG, universe_hash

NAMESPACE = CONFIG["features"]["row_id_namespace"]
SAMPLE_MODULUS = CONFIG["features"]["sample_modulus"]
UNIVERSE_HASH = universe_hash()


def row_id(date: str, symbol: str, segment: str, event_index: int, timestamp_ns: int, sequence: int) -> str:
    payload = f"{date}|{symbol}|{segment}|{event_index}|{timestamp_ns}|{sequence}|{UNIVERSE_HASH}|{NAMESPACE}"
    return hashlib.sha256(payload.encode()).hexdigest()


def hash_bucket(identifier: str, modulus: int) -> int:
    return int(identifier[:16], 16) % modulus


def keep_id(identifier: str, modulus: int = SAMPLE_MODULUS) -> bool:
    return hash_bucket(identifier, modulus) == 0


def hash_mask(identifiers, modulus: int) -> np.ndarray:
    return np.fromiter((hash_bucket(x, modulus) == 0 for x in identifiers), bool, len(identifiers))
