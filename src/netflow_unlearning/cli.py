"""Command-line entry point: ``netflow-unlearn``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ExperimentConfig
from .presets import (
    DEFAULT_EXTRAS,
    DEFAULT_METHODS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLE_ROWS_PER_DATASET,
    DEFAULT_SCRUB_LR_SWEEP,
    DEFAULT_SEEDS,
    DEFAULT_SSD_ALPHA_SWEEP,
    EXTRAS,
    MODEL_SCALES,
    MODES,
    describe,
    left_out,
    make_config,
)

REPORT_TABLES = [
    "summary.csv",
    "summary_aggregated.csv",
    "all_efficiency.csv",
    "all_method_diagnostics.csv",
]
DETECTOR_COLUMNS = [
    "architecture", "model", "f1_mean", "f1_vs_mlp_mean", "f1_vs_transformer_mean",
    "recall_at_1%_mean", "recall_at_1%_vs_mlp_mean", "recall_at_1%_vs_transformer_mean",
    "unseen_attack_recall_at_1%_mean", "false_alarm_rate_at_1%_mean",
]
# Tables of the optional stages and the columns worth printing (all if empty).
STAGE_REPORT_TABLES = {
    "false_alarms/summary_aggregated.csv": [
        "architecture", "model", "operating_point", "retained_recall_mean",
        "retained_recall_minus_retrained_mean", "retained_attack_type_recall_mean",
        "retained_rare_attack_recall_mean", "retained_false_alerts_per_million_benign_mean",
    ],
    "retrain_noise/method_vs_noise.csv": [
        "architecture", "method", "retained_abs_f1_gap", "forgotten_abs_f1_gap",
        "retained_js_divergence", "forgotten_js_divergence", "abs_mia_auc_gap",
    ],
    "sum_detector/summary_aggregated.csv": DETECTOR_COLUMNS,
    "sum_detector/departures_aggregated.csv": [
        "leaving_flows_mean", "remaining_flows_mean", "departure_seconds_mean",
        "rebuild_from_flows_seconds_mean",
    ],
    "separate_models/summary_aggregated.csv": DETECTOR_COLUMNS,
    "weight_tests/weight_tests_aggregated.csv": [
        "architecture", "method", "test", "setting", "changed_weights_fraction_mean",
        "retained_f1_mean", "share_of_lost_f1_recovered_mean",
        "forgotten_js_from_retrained_mean", "abs_mia_auc_gap_mean",
    ],
    "weight_tests/selection_aggregated.csv": [
        "architecture", "method", "layer", "weights_mean", "changed_fraction_mean",
        "share_of_retained_importance_changed_mean",
    ],
    "random_deletion/whole_vs_control_aggregated.csv": [
        "architecture", "control", "method", "whole_network_abs_f1_gap_mean",
        "control_abs_f1_gap_mean", "extra_abs_f1_gap_mean", "extra_abs_f1_gap_ci95_half_width",
        "extra_abs_mia_auc_gap_mean", "extra_abs_mia_auc_gap_ci95_half_width",
    ],
    "sequential/trajectory_summary_aggregated.csv": [],
    "sequential/step_metrics_aggregated.csv": [],
    "sequential/sequential_vs_joint.csv": [],
}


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
            model_scale=args.model_scale,
        )
        kwargs.setdefault("output_dir", DEFAULT_OUTPUT_DIR)
    return make_config(
        args.mode,
        smoke_root=args.smoke_root,
        methods=args.methods or DEFAULT_METHODS,
        **kwargs,
    )


def _expand_extras(names: list[str]) -> list[str]:
    unknown = sorted(set(names) - {*EXTRAS, "all", "none"})
    if unknown:
        raise SystemExit(f"Unknown extras {unknown}; choose from {list(EXTRAS)}, all, none")
    if "none" in names:
        if len(names) > 1:
            raise SystemExit("'none' cannot be combined with other extras")
        return []
    return list(EXTRAS) if "all" in names else list(names)


def cmd_run(args: argparse.Namespace) -> int:
    from .experiment import run_experiment  # heavy import (torch)

    config = _build_config(args)
    extras = _expand_extras(args.extras)
    print(describe(config, None if args.config else args.mode))
    print(f"Extras after the main run: {extras or 'none'}")
    print("NOT included in this command:")
    for item in left_out(config, extras, args.sequential):
        print(f"  - {item}")
    if "weight-tests" in extras:
        from .weight_tests import default_methods

        if not default_methods(config):
            raise SystemExit("weight-tests needs dc_ssd among the methods of the run")
    if "random-deletion" in extras:
        from .random_deletion import describe_cost

        print(describe_cost(config))
    if args.sequential:
        from .sequential import describe_plan, make_plan

        print(describe_plan(make_plan(config)))
    if args.dry_run:
        return 0
    result_dir = run_experiment(config, run_dir=args.run_dir)
    print(f"Completed run: {result_dir}")
    if not extras and not args.sequential:
        return 0

    from .extras import run_extras
    from .stage import FinishedRun

    finished = FinishedRun.open(result_dir)  # shared, so data loads only once
    failed = run_extras(finished, extras)
    if args.sequential:
        from .sequential import run_sequential

        run_sequential(finished)
    return 1 if failed else 0


def cmd_extras(args: argparse.Namespace) -> int:
    from .extras import run_extras  # heavy import (torch)

    names = _expand_extras(args.names)
    if (args.controls or args.methods) and "random-deletion" not in names:
        raise SystemExit("--controls and --methods apply to random-deletion only")
    failed = run_extras(
        args.run_dir, names,
        controls=args.controls, methods=args.methods, device=args.device,
    )
    return 1 if failed else 0


def cmd_sequence(args: argparse.Namespace) -> int:
    from .sequential import run_sequential  # heavy import (torch)

    run_sequential(
        args.run_dir,
        depth=args.depth,
        methods=args.methods,
        sweeps=args.sweeps,
        device=args.device,
    )
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    config = _build_config(args)
    config.to_json(args.out)
    print(f"Wrote {args.out}")
    return 0


def _report_stage(path: Path, columns: list[str], max_rows: int) -> None:
    """Print one stage table; those with chosen columns are short, so all rows."""

    import pandas as pd

    frame = pd.read_csv(path)
    if "forgotten_domain" in frame:
        print("(averages over all deleted networks; the file has each one and more columns)")
        frame = frame[frame["forgotten_domain"] == "ALL"]
    if "measure" in frame:
        print("(distance from retraining, in multiples of the distance between two retrainings)")
        frame = frame.pivot(
            index=["architecture", "method"], columns="measure",
            values="times_natural_difference",
        ).reset_index()
    if columns:
        present = [column for column in columns if column in frame]  # a run may lack one model
        frame = frame[present].rename(columns=lambda name: name.removesuffix("_mean"))
    limit = None if columns else max_rows
    print(frame.round(4).to_string(index=False, na_rep="-", max_rows=limit))


def cmd_report(args: argparse.Namespace) -> int:
    import pandas as pd

    sort_keys = ["architecture", "forgotten_domain", "method"]
    run_dir = Path(args.run_dir)
    with pd.option_context(
        "display.max_rows", args.max_rows, "display.max_columns", None,
        "display.width", 200,
    ):
        for name in REPORT_TABLES:
            path = run_dir / name
            print(f"\n=== {name} ===")
            if not path.exists():
                print("(missing)")
                continue
            frame = pd.read_csv(path)
            keys = [k for k in sort_keys if k in frame.columns]
            print(frame.sort_values(keys) if keys else frame)
    for name, columns in STAGE_REPORT_TABLES.items():
        if (run_dir / name).with_name("completed.json").exists():
            print(f"\n=== {name} ===")
            _report_stage(run_dir / name, columns, args.max_rows)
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
    parser.add_argument("--model-scale", choices=sorted(MODEL_SCALES), default="paper",
                        help="model size: 'paper' (default) is the small published "
                             "size; 'large' has 46 to 141 times more weights")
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
    run.add_argument("--extras", nargs="+", choices=[*EXTRAS, "all", "none"],
                     default=list(DEFAULT_EXTRAS), metavar="NAME",
                     help="optional stages to run afterwards: "
                          f"{', '.join(EXTRAS)}, all or none "
                          f"(default: {' '.join(DEFAULT_EXTRAS)}; "
                          "'extras' adds them to a finished run)")
    run.add_argument("--sequential", action="store_true",
                     help="afterwards also test deletions arriving one after another "
                          "(off by default; 'sequence' adds it to a finished run)")
    run.set_defaults(func=cmd_run)

    extra = sub.add_parser("extras", help="add optional stages to a finished run")
    extra.add_argument("run_dir", type=Path)
    extra.add_argument("names", nargs="*", default=list(DEFAULT_EXTRAS), metavar="NAME",
                       help=f"{', '.join(EXTRAS)} or all "
                            f"(default: {' '.join(DEFAULT_EXTRAS)})")
    extra.add_argument("--controls", nargs="+",
                       help="random-deletion only: random, class-matched and/or "
                            "conversations (default: the first two)")
    extra.add_argument("--methods", nargs="+",
                       help="random-deletion only: method labels from the run")
    extra.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    extra.set_defaults(func=cmd_extras)

    seq = sub.add_parser(
        "sequence", help="add the sequential-deletion stage to a finished run"
    )
    seq.add_argument("run_dir", type=Path)
    seq.add_argument("--depth", type=int,
                     help="deletions in a row (default: all but one domain)")
    chosen = seq.add_mutually_exclusive_group()
    chosen.add_argument("--methods", nargs="+", help="method labels from the run")
    chosen.add_argument("--sweeps", action="store_true",
                        help="include every alpha and learning-rate variant")
    seq.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    seq.set_defaults(func=cmd_sequence)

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
