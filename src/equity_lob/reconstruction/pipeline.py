"""Restart-safe six-day pipeline from raw ITCH files to verified Top-10 L2 tables."""

from __future__ import annotations

from pathlib import Path

from equity_lob.config import ALL_DATES, CONFIG, SYMBOLS, path, raw_filename, universe_hash
from equity_lob.reconstruction.download import download_resume, require_free_space, source_url, verify_raw
from equity_lob.reconstruction.fingerprint import compare, fingerprint_parquet, fingerprint_replay
from equity_lob.reconstruction.replay import scan, select_universe, write_day
from equity_lob.storage import read_json, write_json


def _artifact(name: str) -> Path:
    return path("artifacts") / "reconstruction" / name


def raw_path(date: str) -> Path:
    return path("raw_itch") / raw_filename(date)


def ensure_raw(date: str) -> dict:
    target = raw_path(date)
    if not target.exists():
        require_free_space(f"download {date}")
        print("download", date, flush=True)
        download_resume(source_url(date), target)
    records_path = _artifact("raw_files.json")
    records = read_json(records_path) if records_path.exists() else {}
    cached = records.get(date)
    if cached and cached["bytes"] == target.stat().st_size:
        return cached
    records[date] = verify_raw(target, date)
    write_json(records_path, records)
    return records[date]


def scan_day(date: str) -> dict:
    target = path("scans") / f"{date}.json"
    if target.exists():
        return read_json(target)
    print("scan", date, flush=True)
    result = scan(raw_path(date), date)
    write_json(target, result)
    return result


def reconstruct_day(date: str, sha: str, symbols: list[str]) -> dict:
    output = path("l2") / date
    top10 = output / "top10_l2_mbp.parquet"
    if not top10.exists():
        require_free_space(f"reconstruct {date}")
        print("reconstruct", date, flush=True)
        write_json(output / "reconstruction.json", write_day(raw_path(date), date, sha, symbols, output))
    stored = fingerprint_parquet(top10)
    print("replay", date, flush=True)
    replayed = fingerprint_replay(raw_path(date), date, sha, symbols)
    checks = compare(stored, replayed)
    result = {
        "date": date,
        "deterministic": all(checks.values()),
        "checks": checks,
        "rows": stored["rows"],
        "canonical_hash": stored["global_hash"],
        "replay_hash": replayed["global_hash"],
        "live_orders_end": replayed["live_orders_end"],
        "session": replayed["session"],
    }
    write_json(_artifact(f"{date}.json"), result)
    if not result["deterministic"]:
        raise RuntimeError(f"stored and replayed L2 fingerprints differ on {date}: {checks}")
    return result


def run(dates: tuple[str, ...] = ALL_DATES) -> dict:
    raw = {date: ensure_raw(date) for date in dates}
    scans = {date: scan_day(date) for date in dates}
    for date, result in scans.items():
        if result["lifecycle_violations"]:
            raise RuntimeError(f"lifecycle violations on {date}: {result['lifecycle_violations']}")
    # A single-day replay uses the configured symbols. Re-ranking on a subset
    # can omit the ranking date and would invalidate the full study manifest.
    full_study = set(dates) == set(ALL_DATES)
    if full_study:
        universe = select_universe(scans, CONFIG["universe"]["ranking_date"], CONFIG["universe"]["size"])
        if len(universe["symbols"]) < CONFIG["universe"]["minimum_size"]:
            raise RuntimeError(f"universe too small: {universe['symbols']}")
        if tuple(universe["symbols"]) != SYMBOLS:
            raise RuntimeError(f"selected universe {universe['symbols']} differs from configured {list(SYMBOLS)}")
        write_json(_artifact("universe.json"), {**universe, "universe_hash": universe_hash()})
    days = [reconstruct_day(date, raw[date]["sha256"], list(SYMBOLS)) for date in dates]
    summary = {
        "protocol": CONFIG["source"]["protocol"],
        "symbols": list(SYMBOLS),
        "universe_hash": universe_hash(),
        "messages": sum(scans[d]["messages"] for d in dates),
        "l2_rows": sum(day["rows"] for day in days),
        "closed_orders": sum(scans[d]["closed_orders"] for d in dates),
        "days": [
            {
                "date": day["date"],
                "raw_bytes": raw[day["date"]]["bytes"],
                "messages": scans[day["date"]]["messages"],
                "l2_rows": day["rows"],
                "canonical_hash": day["canonical_hash"],
                "closed_orders": scans[day["date"]]["closed_orders"],
                "live_orders_end": scans[day["date"]]["live_orders_end"],
                "lifecycle_violations": sum(scans[day["date"]]["lifecycle_violations"].values()),
            }
            for day in days
        ],
    }
    if full_study:
        write_json(_artifact("summary.json"), summary)
    return summary
