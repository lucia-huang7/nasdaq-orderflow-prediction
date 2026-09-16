"""Checks of the public, download-free benchmark and its separation from new runs."""

import json
import shutil

import pandas as pd
import pytest

from equity_lob import config
from equity_lob.cli import main
from equity_lob.modeling.verify import verify


def test_verify_published_reports(capsys):
    main(["verify-results"])
    report = json.loads(capsys.readouterr().out)
    assert report["model_views_checked"] == 32 and report["paired_comparisons_checked"] == 5
    flow = report["temperature_scaled_static_minus_static_flow"]
    assert flow["positive_blocks"] == flow["blocks"] == 130
    assert flow["endpoint_weighted_mean"] == pytest.approx(0.07309301224)
    assert flow["equal_block_mean"] == pytest.approx(0.07664307067)
    assert flow["omit_one_symbol"] == pytest.approx([0.07359886957, 0.07956547479])
    assert flow["omit_one_time_window"] == pytest.approx([0.07630536818, 0.07715468143])


def test_verify_rejects_inconsistent_loss(tmp_path):
    data = shutil.copytree(config.path("reports") / "data", tmp_path / "data")
    blocks = pd.read_parquet(data / "block_metrics.parquet")
    blocks.loc[0, "log_loss"] += 0.1
    blocks.to_parquet(data / "block_metrics.parquet", index=False)
    with pytest.raises(ValueError, match="pooled loss"):
        verify(data)


def test_label_rules_share_raw_book_but_never_share_outputs(monkeypatch):
    paths = {}
    for rule in ("legacy_float", "itch_units"):
        monkeypatch.setattr(config, "DIRECTION_RULE", rule)
        paths[rule] = [config.path("features"), config.path("sequence_shards"), config.run_dir()]
        assert config.path("l2") == config.ROOT / "data/processed/l2"
        assert config.path("reports") != config.run_dir() / "reports"
    assert set(paths["legacy_float"]).isdisjoint(paths["itch_units"])
