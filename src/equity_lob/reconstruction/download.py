"""Resumable downloads and integrity checks for official NASDAQ ITCH daily files."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

from equity_lob.config import CONFIG, ROOT, raw_filename
from equity_lob.storage import sha256_file


def require_free_space(stage: str, minimum_gib: float | None = None) -> None:
    minimum = (minimum_gib if minimum_gib is not None else CONFIG["features"]["minimum_free_gib"]) * (1 << 30)
    free = shutil.disk_usage(ROOT).free
    if free < minimum:
        raise RuntimeError(f"insufficient disk space before {stage}: {free} bytes free")


def download_resume(url: str, destination: Path, expected_md5: str | None = None) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with urllib.request.urlopen(request) as source:
        mode = "ab" if start and getattr(source, "status", 200) == 206 else "wb"
        with partial.open(mode) as target:
            while block := source.read(8 << 20):
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
    md5 = None
    if expected_md5:
        digest = hashlib.md5()
        with partial.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        md5 = digest.hexdigest()
        if md5.lower() != expected_md5.lower():
            raise ValueError("official MD5 mismatch")
    os.replace(partial, destination)
    return {"url": url, "bytes": destination.stat().st_size, "official_md5": md5, "sha256": sha256_file(destination)}


def source_url(date: str) -> str:
    return CONFIG["source"]["base_url"] + raw_filename(date)


def verify_raw(path: Path, date: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    expected = CONFIG["source"]["raw_bytes"][date]
    if path.stat().st_size != expected:
        raise ValueError(f"{date} raw size {path.stat().st_size} differs from expected {expected}")
    with gzip.open(path, "rb") as handle:
        for _ in iter(lambda: handle.read(8 << 20), b""):
            pass
    return {
        "date": date,
        "filename": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "gzip": True,
        "url": source_url(date),
    }
