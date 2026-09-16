"""Command-line entry point for every pipeline stage from raw ITCH files to figures."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from equity_lob.config import ALL_DATES, path, run_dir


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, default=str))


def _download(args: argparse.Namespace) -> None:
    from equity_lob.reconstruction.pipeline import ensure_raw

    _print([ensure_raw(date) for date in args.dates])


def _reconstruct(args: argparse.Namespace) -> None:
    from equity_lob.reconstruction.pipeline import run

    _print(run(tuple(args.dates)))


def _features(args: argparse.Namespace) -> None:
    from equity_lob.features.build import run

    _print(run(args.dates, finalize_transforms=args.fit_transforms))


def _train_cpu(_: argparse.Namespace) -> None:
    from equity_lob.modeling.train import run

    run()


def _evaluate_cpu(_: argparse.Namespace) -> None:
    from equity_lob.modeling.evaluate import export, run

    result = run()
    destination = export()
    _print({k: result[k] for k in ("champion", "message_flow_increment", "rows", "direction_rule")} | {"data": destination})


def _build_shards(_: argparse.Namespace) -> None:
    from equity_lob.sequence_models.data import build_shards

    _print({"rows": build_shards()["rows"]})


def _train_sequence(args: argparse.Namespace) -> None:
    from equity_lob.sequence_models.runner import run

    _print(run(args.device, args.task))


def _verify_results(args: argparse.Namespace) -> None:
    from equity_lob.modeling.verify import verify

    _print(verify(args.reports / "data"))


def _figures(args: argparse.Namespace) -> None:
    from equity_lob.visualization.figures import build

    _print(build(args.reports / "data", args.reports / "figures"))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="equity-lob", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def command(name: str, handler: Callable[[argparse.Namespace], None], help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    command("download", _download, "download and verify raw ITCH days").add_argument(
        "--dates", nargs="+", default=list(ALL_DATES), choices=ALL_DATES
    )
    command("reconstruct", _reconstruct, "scan, select universe, replay Top-10 L2 and verify determinism").add_argument(
        "--dates", nargs="+", default=list(ALL_DATES), choices=ALL_DATES
    )
    features = command("features", _features, "build features, labels and sequence indices per symbol")
    features.add_argument("--dates", nargs="+", default=list(ALL_DATES), choices=ALL_DATES)
    features.add_argument("--fit-transforms", action="store_true", help="fit train-only transforms and write transformed features")
    command("train-cpu", _train_cpu, "walk-forward tuning and final logistic and LightGBM fits")
    command("evaluate-cpu", _evaluate_cpu, "evaluate frozen CPU models on the development day and export results")
    command("build-shards", _build_shards, "write per-symbol sequence shards for neural models")
    sequence = command("train-sequence", _train_sequence, "train the DeepLOB, TCN and hybrid task matrix")
    sequence.add_argument("--device", default="cuda")
    sequence.add_argument("--task", nargs="*", help="restrict to these task IDs")
    for sub in (
        command("verify-results", _verify_results, "check pooled metrics and reproduce paired comparisons from saved tables"),
        command("figures", _figures, "render figures from saved tables"),
    ):
        sub.add_argument(
            "--run",
            dest="reports",
            action="store_const",
            const=run_dir() / "reports",
            default=path("reports"),
            help="use the latest evaluation for the configured label rule instead of the published reports",
        )
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
