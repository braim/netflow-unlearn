"""Command-line entry point: ``netflow-unlearn``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ExperimentConfig
from .presets import (
    DEFAULT_METHODS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLE_ROWS_PER_DATASET,
    DEFAULT_SCRUB_LR_SWEEP,
    DEFAULT_SEEDS,
    DEFAULT_SSD_ALPHA_SWEEP,
    MODES,
    describe,
    make_config,
)

REPORT_TABLES = [
    "summary.csv",
    "summary_aggregated.csv",
    "all_efficiency.csv",
    "all_method_diagnostics.csv",
]


def _build_config(args: argparse.Namespace) -> ExperimentConfig:
    if args.config:
        config = ExperimentConfig.from_json(args.config)
        if args.methods:
            config.unlearning.methods = list(args.methods)
        if args.device:
            config.runtime.device = args.device
        if args.output_dir:
            config.runtime.output_dir = str(Path(args.output_dir).resolve())
        config.validate()
        return config

    kwargs: dict[str, object] = {}
    if args.device:
        kwargs["device"] = args.device
    if args.output_dir:
        kwargs["output_dir"] = args.output_dir
    if args.mode != "smoke":
        kwargs.update(
            data_dir=args.data_dir,
            allow_kaggle_download=not args.no_kaggle,
            sample_rows_per_dataset=(
                None if args.sample_rows == 0 else args.sample_rows
            ),
            seeds=args.seeds,
            drop_feature_duplicates=not args.keep_feature_duplicates,
            ssd_alpha_sweep=args.ssd_alpha_sweep,
            scrub_lr_sweep=args.scrub_lr_sweep,
            save_predictions=args.save_predictions,
            csv_encoding=args.encoding,
        )
        kwargs.setdefault("output_dir", DEFAULT_OUTPUT_DIR)
    return make_config(
        args.mode,
        smoke_root=args.smoke_root,
        methods=args.methods or DEFAULT_METHODS,
        **kwargs,
    )


def cmd_run(args: argparse.Namespace) -> int:
    from .experiment import run_experiment  # heavy import (torch)

    config = _build_config(args)
    print(describe(config, None if args.config else args.mode))
    if args.dry_run:
        return 0
    result_dir = run_experiment(config, run_dir=args.run_dir)
    print(f"Completed run: {result_dir}")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    config = _build_config(args)
    config.to_json(args.out)
    print(f"Wrote {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    import pandas as pd

    sort_keys = ["architecture", "forgotten_domain", "method"]
    with pd.option_context(
        "display.max_rows", args.max_rows, "display.max_columns", None,
        "display.width", 200,
    ):
        for name in REPORT_TABLES:
            path = Path(args.run_dir) / name
            print(f"\n=== {name} ===")
            if not path.exists():
                print("(missing)")
                continue
            frame = pd.read_csv(path)
            keys = [k for k in sort_keys if k in frame.columns]
            print(frame.sort_values(keys) if keys else frame)
    return 0


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=MODES, default="smoke",
                        help="preset to use (default: smoke)")
    parser.add_argument("--config", type=Path,
                        help="JSON config file (overrides --mode presets)")
    parser.add_argument("--data-dir", default="datasets",
                        help="local folder searched for the NF-v3 files")
    parser.add_argument("--output-dir", help="where timestamped runs are written")
    parser.add_argument("--no-kaggle", action="store_true",
                        help="never fall back to downloading from Kaggle")
    parser.add_argument("--sample-rows", type=int,
                        default=DEFAULT_SAMPLE_ROWS_PER_DATASET,
                        help="uniform per-dataset row cap; 0 disables the cap")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--methods", nargs="+", choices=DEFAULT_METHODS)
    parser.add_argument("--ssd-alpha-sweep", type=float, nargs="*",
                        default=DEFAULT_SSD_ALPHA_SWEEP)
    parser.add_argument("--scrub-lr-sweep", type=float, nargs="*",
                        default=DEFAULT_SCRUB_LR_SWEEP)
    parser.add_argument("--keep-feature-duplicates", action="store_true",
                        help="do not drop repeated (feature vector, label) rows")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--encoding", default="utf-8", help="CSV encoding")
    parser.add_argument("--smoke-root",
                        help="where smoke mode writes synthetic CSVs (default: temp dir)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="netflow-unlearn",
        description="Leave-one-domain-out NetFlow machine-unlearning benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the full multi-method experiment")
    _add_config_args(run)
    run.add_argument("--run-dir", help="exact run directory (must not exist)")
    run.add_argument("--dry-run", action="store_true",
                     help="build and print the config without running")
    run.set_defaults(func=cmd_run)

    cfg = sub.add_parser("config", help="write the resolved config to JSON")
    _add_config_args(cfg)
    cfg.add_argument("out", type=Path)
    cfg.set_defaults(func=cmd_config)

    rep = sub.add_parser("report", help="print the main result tables of a run")
    rep.add_argument("run_dir", type=Path)
    rep.add_argument("--max-rows", type=int, default=60)
    rep.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
