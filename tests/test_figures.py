"""Figure rendering and README consistency checks against the exported results in reports/data."""

import json

import pandas as pd

from equity_lob.config import ROOT
from equity_lob.visualization.figures import FULL_MODEL, build

DATA = ROOT / "reports" / "data"


def test_figures_render_from_reports_data(tmp_path):
    names = build(DATA, tmp_path)
    assert names == [
        "ablation",
        "data_scale",
        "message_flow_heatmap",
        "model_benchmark",
        "per_stock_flow_gain",
        "per_stock_mcc",
        "signal_deciles",
    ]
    assert all((tmp_path / f"{n}.png").stat().st_size > 0 for n in names)


def test_readme_figures_exist():
    readme = (ROOT / "README.md").read_text()
    for name in ("message_flow_heatmap", "model_benchmark", "signal_deciles", "ablation"):
        assert f"reports/figures/{name}.svg" in readme and (ROOT / "reports" / "figures" / f"{name}.svg").is_file()


def test_readme_headline_numbers_match_results():
    readme = (ROOT / "README.md").read_text()
    results = json.loads((DATA / "development_results.json").read_text())
    summary = json.loads((DATA / "dataset_summary.json").read_text())
    champion = results["metrics"][FULL_MODEL]
    comparison = results["comparisons"]["static_flow_vs_static_lgbm"]
    assert f"{summary['messages']:,}" in readme and f"{summary['l2_rows']:,}" in readme
    assert f"{summary['closed_orders']:,}" in readme and all(day["lifecycle_violations"] == 0 for day in summary["days"])
    prior = results["metrics"]["train_prior__none"]["log_loss"]
    assert f"{prior:.4f}" in readme and f"{100 * (1 - champion['log_loss'] / prior):.1f}%" in readme
    assert f"{champion['directional_auc']:.4f}" in readme and f"{champion['macro_f1']:.4f}" in readme and f"{champion['mcc']:.4f}" in readme
    assert f"{champion['spearman_ic']:.4f}" in readme and f"{comparison['mean_delta']:.5f}" in readme
    metrics = pd.read_parquet(DATA / "candidate_metrics.parquet").set_index("model_view")
    assert f"{metrics.loc['logistic_imbalance_only__none', 'log_loss']:.4f}" in readme
