"""Project root discovery, research configuration and chronological split rules."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_NAME = "configs/research.yaml"


def _find_root() -> Path:
    override = os.environ.get("EQUITY_LOB_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (candidate / CONFIG_NAME).is_file():
            return candidate
    raise RuntimeError(f"cannot locate project root containing {CONFIG_NAME}")


ROOT = _find_root()


@lru_cache(maxsize=1)
def load_config() -> dict:
    with (ROOT / CONFIG_NAME).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


CONFIG = load_config()

TRAIN_DATES: tuple[str, ...] = tuple(CONFIG["dates"]["train"])
DEVELOPMENT_DATE: str = CONFIG["dates"]["development"]
LOCKED_DATES: tuple[str, ...] = tuple(CONFIG["dates"]["locked"])
ALL_DATES: tuple[str, ...] = (*TRAIN_DATES, DEVELOPMENT_DATE, *LOCKED_DATES)
SYMBOLS: tuple[str, ...] = tuple(CONFIG["universe"]["symbols"])

OPEN_NS: int = CONFIG["session"]["open_ns"]
CLOSE_NS: int = CONFIG["session"]["close_ns"]
BLOCK_NS: int = CONFIG["session"]["block_minutes"] * 60 * 1_000_000_000
DEPTH: int = CONFIG["book"]["depth"]
TICK: float = CONFIG["book"]["tick_size"]
DIRECTION_RULE: str = CONFIG["features"]["direction_rule"]
if DIRECTION_RULE not in ("itch_units", "legacy_float"):
    raise ValueError(f"unknown direction rule: {DIRECTION_RULE}")


def path(name: str) -> Path:
    base = ROOT / CONFIG["paths"][name]
    # Only the raw feed and the reconstructed book are independent of the target.
    return base / DIRECTION_RULE if name in ("features", "sequence_shards") else base


def run_dir() -> Path:
    """Keep fitted transforms, models and exports separate for each target definition."""
    return path("artifacts") / DIRECTION_RULE


def raw_filename(date: str) -> str:
    year, month, day = date.split("-")
    return f"{month}{day}{year}.NASDAQ_ITCH50.gz"


def universe_hash(symbols: tuple[str, ...] | list[str] = SYMBOLS) -> str:
    return hashlib.sha256("\n".join(symbols).encode()).hexdigest()


def require_unlocked(date: str, allow_development: bool = False) -> None:
    if date in LOCKED_DATES:
        raise PermissionError(f"locked out-of-time date cannot be loaded for modeling: {date}")
    if date == DEVELOPMENT_DATE and not allow_development:
        raise PermissionError(f"development date requires explicit evaluation access: {date}")
    if date not in ALL_DATES:
        raise ValueError(f"unknown trading date: {date}")
