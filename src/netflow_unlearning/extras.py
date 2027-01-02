"""Run the optional stages of a finished run, one after another."""

from __future__ import annotations

import traceback
from collections.abc import Sequence
from pathlib import Path

from .false_alarms import run_false_alarms
from .presets import DEFAULT_EXTRAS, EXTRAS
from .random_deletion import run_random_deletion
from .retrain_noise import run_retrain_noise
from .separate_models import run_separate_models
from .sisa import run_sisa
from .stage import FinishedRun
from .sum_detector import run_sum_detector
from .weight_tests import run_weight_tests


def run_extras(
    run_dir: str | Path | FinishedRun,
    names: Sequence[str] = DEFAULT_EXTRAS,
    *,
    controls: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    device: str | None = None,
) -> list[str]:
    """Run the named stages and return those that failed.

    The data is loaded once. Finished stages are skipped, and a stage that fails
    never stops the others. ``controls`` and ``methods`` apply to
    ``random-deletion`` only.
    """

    unknown = set(names) - set(EXTRAS)
    if unknown:
        raise ValueError(f"Unknown extras {sorted(unknown)}; choose from {list(EXTRAS)}")
    run = FinishedRun.open(run_dir, device)
    stages = {
        "false-alarms": lambda: run_false_alarms(run),
        "retrain-noise": lambda: run_retrain_noise(run),
        "sum-detector": lambda: run_sum_detector(run),
        "separate-models": lambda: run_separate_models(run),
        "sisa": lambda: run_sisa(run),
        "weight-tests": lambda: run_weight_tests(run),
        "random-deletion": lambda: run_random_deletion(
            run, controls=controls, methods=methods
        ),
    }
    failed = []
    for name in [name for name in EXTRAS if name in names]:  # cheapest first
        if (run.path / name.replace("-", "_") / "completed.json").exists():
            print(f"[extras] {name}: already complete, skipped")
            continue
        if name == "retrain-noise" and len(run.config.training.seeds) < 2:
            print(f"[extras] {name}: skipped, it needs a run with at least two seeds")
            continue
        try:
            stages[name]()
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed:
        print(
            f"[extras] FAILED: {', '.join(failed)}. The main results are not affected. "
            f"To continue, repeat: netflow-unlearn extras {run.path} {' '.join(failed)}"
        )
    return failed
