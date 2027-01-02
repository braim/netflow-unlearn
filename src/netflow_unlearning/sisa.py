"""Optional stage: SISA, where the networks' own models vote together.

SISA (Bourtoule et al., IEEE S&P 2021) splits the training data into shards,
trains one model on each shard alone and lets the models vote. Here every
network is a shard, which is the best case for a network that leaves: its model
is deleted, nothing is trained again, and the other models never saw its flows.
If shards mixed the networks, every model would have to be trained again.

Forgetting is therefore exact. The question is what voting costs in detection,
next to one shared model retrained without the same network, on the same flows
and with the same rules as ``separate_models`` and ``sum_detector``:

* ``sisa``: the models' class probabilities are averaged. This is the main
  result; the paper does this where a vote on labels was too weak;
* ``sisa-majority``: most models have to raise an alarm, the paper's default;
* ``sisa-any-alarm``: one model is enough, within one false-alarm budget that
  each network sets on its own benign flows. This rule is not from the paper;
* ``sisa-all-networks``: ``sisa`` before the departure;
* ``own-model-only``: no vote.

The models are those of ``separate_models``. Missing ones are trained as there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import separate_models
from .experiment import _safe_name
from .false_alarms import (
    MIN_EXPECTED_ALARMS,
    TARGET_RATES,
    _measure,
    _measure_all,
    attack_scores,
)
from .separate_models import OWN, own_model
from .stage import (
    ORIGINAL,
    RETRAINED,
    FinishedRun,
    Rows,
    aggregate_across_seeds,
    load_checkpoint,
    run_stage,
)
from .sum_detector import MEASURED, _f1, _reliable, any_alarm, compare_detectors, only_own
from .training import TensorState

STAGE = "sisa"
AVERAGE = "sisa"
MAJORITY = "sisa-majority"
ANY = "sisa-any-alarm"
VOTES = (AVERAGE, MAJORITY, ANY)
BEFORE = "sisa-all-networks"


def vote(rule: str, members: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """One score per flow of a network from the class probabilities of several models.

    Each member holds the probabilities that one model gives to this network's
    test flows and to its benign validation flows.
    """

    if rule == AVERAGE:
        return {
            part: attack_scores(
                np.mean([member[part] for member in members], axis=0, dtype=np.float64)
            )
            for part in members[0]
        }
    scores = [
        {part: attack_scores(values) for part, values in member.items()} for member in members
    ]
    if rule == MAJORITY:
        # Most models are above a cutoff exactly when the middle one is. With an
        # even number, the two in the middle decide a tie together.
        return {part: np.median([score[part] for score in scores], axis=0) for part in scores[0]}
    if rule == ANY:
        return any_alarm(*scores)
    raise ValueError(f"Unknown vote {rule!r}")


def _usable(rule: str, rows: Rows) -> Rows:
    """Leave out cutoffs that a rule cannot have."""

    if rule != ANY:
        return rows
    # Its scores are counts of one network's benign flows.
    return [row for row in only_own(rows) if row["operating_point"] != "p>=0.5"]


def _member(
    run: FinishedRun, architecture: str, seed: int, name: str, folder: Path
) -> tuple[TensorState, dict[str, object]]:
    """The model trained on this network alone, and where it comes from."""

    earlier = run.path / separate_models.STAGE / architecture / f"seed_{seed}"
    saved = earlier / f"only_{_safe_name(name)}.pt"
    if (earlier / "done.json").exists() and saved.exists():
        payload = load_checkpoint(saved)
        return payload["state_dict"], {**payload["metadata"], "source": "separate_models stage"}
    return own_model(run, architecture, seed, name, folder)


def _votes(run: FinishedRun, architecture: str, seed: int, folder: Path) -> dict[str, Rows]:
    """All votes of one set of models, next to the shared models of this seed."""

    names = tuple(run.domains)
    flows = {}
    for name, split in run.domains.items():
        flows[f"test|{name}"] = split.x_test
        flows[f"validation|{name}"] = split.x_val[split.y_val == 0]
    answers = {}
    training: Rows = []
    for member, split in run.domains.items():
        state, cost = _member(run, architecture, seed, member, folder)
        training.append({
            "architecture": architecture, "seed": seed, "network": member,
            "training_flows": len(split.y_train), **cost,
        })
        output = run.predict(architecture, state, flows)
        answers[member] = {
            name: {part: output[f"{part}|{name}"] for part in ("test", "validation")}
            for name in names
        }

    @cache
    def scores(rule: str, present: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
        """The vote of the models that are present, on the flows of every network."""

        return {name: vote(rule, [answers[member][name] for member in present]) for name in names}

    def measure(
        base: Mapping[str, object], result: Mapping[str, Mapping[str, np.ndarray]]
    ) -> tuple[Rows, Rows]:
        return _measure(
            run,
            {"architecture": architecture, "seed": seed, **base},
            {name: result[name]["test"] for name in names},
            {name: result[name]["validation"] for name in names},
        )

    tables = _measure_all(run, architecture, seed, (ORIGINAL, RETRAINED))
    networks, types = tables["by_network"], tables["by_attack_type"]
    alone = {name: scores(AVERAGE, (name,))[name] for name in names}
    for leaving in names:
        staying = tuple(name for name in names if name != leaving)
        measured = measure({"forgotten_domain": leaving, "model": OWN}, alone)
        for rows, more in zip((networks, types), measured, strict=True):
            rows += only_own(more)
        votes = {BEFORE: (AVERAGE, names), **{rule: (rule, staying) for rule in VOTES}}
        for model, (rule, present) in votes.items():
            measured = measure(
                {"forgotten_domain": leaving, "model": model}, scores(rule, present)
            )
            for rows, more in zip((networks, types), measured, strict=True):
                rows += _usable(rule, more)

    # Every group again on its own networks, for departures of more than one.
    by_group: Rows = []
    for size in range(1, len(names) + 1):
        for present in combinations(names, size):
            base = {
                "present": " + ".join(present), "networks_present": size,
                "forgotten_domain": None,
            }
            for rule in VOTES:
                rows, _ = measure({**base, "model": rule}, scores(rule, present))
                by_group += [
                    row for row in _usable(rule, only_own(rows))
                    if row["evaluation_domain"] in present
                ]
    for row in networks + by_group:
        row["cutoff"] = row.pop("cutoff_log_odds")
        row["f1_attack"] = _f1(row)
    return {
        "by_network": networks, "by_attack_type": types,
        "by_group": by_group, "training": training,
    }


def _summarize(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    groups = [
        "architecture", "model", "present", "networks_present", "operating_point",
        "evaluation_domain",
    ]
    return {
        **compare_detectors(tables),
        "by_group_aggregated": aggregate_across_seeds(
            _reliable(tables["by_group"])[[*groups, "seed", *MEASURED]], groups
        ),
    }


def run_sisa(run_dir: str | Path | FinishedRun, *, device: str | None = None) -> Path:
    """Let the networks' own models of a finished run vote, and every network leave."""

    run = FinishedRun.open(run_dir, device)

    def work(architecture: str, seed: int):
        return lambda folder: _votes(run, architecture, seed, folder)

    return run_stage(
        run,
        STAGE,
        {
            "votes": VOTES,
            "target_rates": TARGET_RATES,
            "min_expected_alarms": MIN_EXPECTED_ALARMS,
        },
        {f"{a}/seed_{s}": work(a, s) for a, s in run.models},
        _summarize,
    )
