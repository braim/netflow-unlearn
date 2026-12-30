"""Optional stage: would one model per network do just as well?

If every network had its own model, nothing would have to be unlearned: a
network would leave by deleting its model, and the others would not change. A
shared model is worth its trouble only where it detects more. This stage
measures that, on the same flows and with the same rules as ``false_alarms``:

* ``original``: one model trained on all networks;
* ``retrained``: one model trained on the networks that stay after a departure;
* ``own-model-only``: every network is watched by a model of its own.

Own models use the recipe and the initial weights of the main run. They equal
retraining without all other networks, so those already saved by the sequential
stage are read; the rest are trained here.
"""

from __future__ import annotations

from pathlib import Path

from .experiment import _safe_name, _save_checkpoint
from .false_alarms import (
    MIN_EXPECTED_ALARMS,
    TARGET_RATES,
    _measure,
    _measure_all,
    attack_scores,
)
from .stage import ORIGINAL, RETRAINED, FinishedRun, Rows, load_checkpoint, run_stage
from .sum_detector import _f1, compare_detectors, only_own
from .training import TensorState, train_model
from .utils import log_step

STAGE = "separate_models"
OWN = "own-model-only"


def own_model(
    run: FinishedRun, architecture: str, seed: int, name: str, folder: Path,
    reuse: bool = True,
) -> tuple[TensorState, dict[str, object]]:
    """The model trained on this network alone, and where it comes from."""

    others = "+".join(_safe_name(other) for other in run.domains if other != name)
    saved = (
        run.path / "sequential" / architecture / f"seed_{seed}"
        / f"retrained_without_{others}.pt"
    )
    if reuse and saved.exists():
        payload = load_checkpoint(saved)
        if payload["metadata"]["retained_domains"] != [name]:
            raise RuntimeError(f"{saved}: unexpected networks")
        return payload["state_dict"], {
            "source": "sequential stage",
            "training_seconds": payload["metadata"]["elapsed_seconds"],
        }
    log_step(9, f"[{STAGE}] training on {name} only")
    result = train_model(
        run.new_model(architecture, seed, run.original(architecture, seed)["initial_state_dict"]),
        run.domains, run.config.training, run.device, seed,
        domain_names=[name], track_domain_deltas=False,
        deterministic=run.config.runtime.deterministic,
    )
    cost = {"source": "this stage", "training_seconds": result.elapsed_seconds}
    _save_checkpoint(folder / f"only_{_safe_name(name)}.pt", result.state_dict, cost)
    return result.state_dict, cost


def _own_and_shared(
    run: FinishedRun, architecture: str, seed: int, folder: Path
) -> dict[str, Rows]:
    """Own models next to the shared ones, for every departure."""

    own = {}
    training: Rows = []
    for name, split in run.domains.items():
        state, cost = own_model(run, architecture, seed, name, folder)
        training.append({
            "architecture": architecture, "seed": seed, "network": name,
            "training_flows": len(split.y_train), **cost,
        })
        probabilities = run.predict(architecture, state, {
            "test": split.x_test, "validation": split.x_val[split.y_val == 0],
        })
        own[name] = {part: attack_scores(values) for part, values in probabilities.items()}

    tables = _measure_all(run, architecture, seed, (ORIGINAL, RETRAINED))
    for forgotten in run.domains:
        measured = _measure(
            run,
            {
                "architecture": architecture, "seed": seed,
                "forgotten_domain": forgotten, "model": OWN,
            },
            {name: scores["test"] for name, scores in own.items()},
            {name: scores["validation"] for name, scores in own.items()},
        )
        for rows, more in zip((tables["by_network"], tables["by_attack_type"]), measured):
            rows += only_own(more)
    for row in tables["by_network"]:
        row["cutoff"] = row.pop("cutoff_log_odds")
        row["f1_attack"] = _f1(row)
    return {**tables, "training": training}


def run_separate_models(run_dir: str | Path | FinishedRun, *, device: str | None = None) -> Path:
    """Compare one model per network with the shared models of a finished run."""

    run = FinishedRun.open(run_dir, device)

    def work(architecture: str, seed: int):
        return lambda folder: _own_and_shared(run, architecture, seed, folder)

    return run_stage(
        run,
        STAGE,
        {"target_rates": TARGET_RATES, "min_expected_alarms": MIN_EXPECTED_ALARMS},
        {f"{a}/seed_{s}": work(a, s) for a, s in run.models},
        compare_detectors,
    )
