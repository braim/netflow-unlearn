"""Optional stage: how many attacks are caught at an acceptable false-alarm rate?

The main tables flag a flow when its attack probability reaches 0.5, which can
raise far more false alarms than an operator would accept. Here the cutoff is
set for a chosen false-alarm rate on benign *validation* flows, and everything
is then measured on test flows. Operating points:

* ``p>=0.5``: the rule of the main tables, for reference;
* ``own@1%``: every network that stays sets its own cutoff;
* ``shared@1%``: one cutoff from all networks that stay. It is the only one
  available for the deleted network, whose own data is gone.

Nothing is trained or changed, so this only adds measurements to a run.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .data import UNNAMED_ATTACK
from .stage import ORIGINAL, RETRAINED, FinishedRun, Rows, aggregate_across_seeds, run_stage

STAGE = "false_alarms"
TARGET_RATES = (0.01, 0.001)
# These rules are fixed in advance and depend only on the data, never on a model.
MIN_EXPECTED_ALARMS = 10  # benign flows must allow at least this many alarms
RARE_SHARE = 0.01  # rare = under 1% of the attacks a network was trained on
MIN_TYPE_FLOWS = 30  # test flows needed before an attack type counts

# A flow is flagged when its score is above the cutoff, so this is p >= 0.5.
HALF = float(np.nextafter(0.0, -1.0))
KEYS = ["architecture", "seed", "forgotten_domain", "model", "operating_point"]


def attack_scores(probabilities: np.ndarray) -> np.ndarray:
    """Log-odds of attack: ranks like the probability but has no ties near 1."""

    safe = np.maximum(np.asarray(probabilities, dtype=np.float64), np.finfo(float).tiny)
    return np.log(safe[:, 1]) - np.log(safe[:, 0])


def cutoff_for_rate(benign_scores: np.ndarray, rate: float) -> float:
    """Lowest observed cutoff with at most ``rate`` of these flows above it."""

    allowed = math.floor(rate * len(benign_scores) + 1e-9)
    position = len(benign_scores) - 1 - allowed
    return float(np.partition(benign_scores, position)[position])


def _enough(flows: int, rate: float) -> bool:
    return flows * rate >= MIN_EXPECTED_ALARMS


def _measure(
    run: FinishedRun,
    base: Mapping[str, object],
    test: Mapping[str, np.ndarray],
    validation: Mapping[str, np.ndarray],
) -> tuple[Rows, Rows]:
    """Results of one model from its scores on test and benign validation flows."""

    forgotten = base["forgotten_domain"]
    pooled = np.concatenate(
        [scores for name, scores in validation.items() if name != forgotten]
    )
    networks: Rows = []
    types: Rows = []
    for name, split in run.domains.items():
        points: list[tuple[str, float | None, np.ndarray | None]] = [("p>=0.5", None, None)]
        for rate in TARGET_RATES:
            if name != forgotten:
                points.append((f"own@{rate * 100:g}%", rate, validation[name]))
            points.append((f"shared@{rate * 100:g}%", rate, pooled))
        scope = "forgotten" if name == forgotten else "retained"
        benign = test[name][split.y_test == 0]
        attacks = test[name][split.y_test == 1]
        named = run.prepared.attack_names.get(name)
        for label, rate, calibration in points:
            cutoff = HALF if rate is None else cutoff_for_rate(calibration, rate)
            false_alarm_rate = float(np.mean(benign > cutoff))
            reliable = rate is None or _enough(len(calibration), rate)
            networks.append({
                **base,
                "operating_point": label,
                "evaluation_domain": name,
                "evaluation_scope": scope,
                "cutoff_log_odds": cutoff,
                "calibration_benign_flows": None if rate is None else len(calibration),
                "test_benign_flows": len(benign),
                "test_attack_flows": len(attacks),
                "enough_flows_for_cutoff": reliable,
                "enough_flows_for_false_alarms": rate is None or _enough(len(benign), rate),
                "recall": float(np.mean(attacks > cutoff)),
                "false_alarm_rate": false_alarm_rate,
                "false_alerts_per_million_benign": 1e6 * false_alarm_rate,
                # Uses test flows to set the cutoff: a cross-check, not deployable.
                "recall_at_exact_test_rate": (
                    math.nan if rate is None
                    else float(np.mean(attacks > cutoff_for_rate(benign, rate)))
                ),
            })
            if named is None:
                continue
            codes = named.test[split.y_test == 1]
            trained = np.bincount(named.train[named.train >= 0], minlength=len(named.names))
            tested = np.bincount(codes, minlength=len(named.names))
            caught = np.bincount(codes[attacks > cutoff], minlength=len(named.names))
            for code in np.flatnonzero(tested):
                share = trained[code] / trained.sum()
                known = named.names[code] != UNNAMED_ATTACK
                types.append({
                    **base,
                    "operating_point": label,
                    "evaluation_domain": name,
                    "evaluation_scope": scope,
                    "attack_type": named.names[code],
                    "train_flows": int(trained[code]),
                    "share_of_training_attacks": float(share),
                    "is_rare": bool(known and share < RARE_SHARE),
                    "test_flows": int(tested[code]),
                    "counted": bool(known and reliable and tested[code] >= MIN_TYPE_FLOWS),
                    "recall": float(caught[code] / tested[code]),
                })
    return networks, types


def _measure_all(
    run: FinishedRun, architecture: str, seed: int, models: Sequence[str] | None = None
) -> dict[str, Rows]:
    arrays = {}
    for name, split in run.domains.items():
        arrays[f"test|{name}"] = split.x_test
        arrays[f"validation|{name}"] = split.x_val[split.y_val == 0]
    networks: Rows = []
    types: Rows = []
    for forgotten in run.domains:
        for model in models or [ORIGINAL, *run.method_labels, RETRAINED]:
            state = run.state(architecture, seed, forgotten, model)
            scores: dict[str, dict[str, np.ndarray]] = {"test": {}, "validation": {}}
            for key, output in run.predict(architecture, state, arrays).items():
                part, name = key.split("|", 1)
                scores[part][name] = attack_scores(output)
            base = {
                "architecture": architecture, "seed": seed,
                "forgotten_domain": forgotten, "model": model,
            }
            by_network, by_type = _measure(run, base, scores["test"], scores["validation"])
            networks += by_network
            types += by_type
    return {"by_network": networks, "by_attack_type": types}


def _summarize(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """One row per model and operating point; unreliable cells are left out."""

    frame = tables["by_network"].copy()
    for column, enough in {
        "recall": "enough_flows_for_cutoff",
        "false_alarm_rate": "enough_flows_for_false_alarms",
        "recall_at_exact_test_rate": "enough_flows_for_false_alarms",
    }.items():
        frame[column] = frame[column].where(frame[enough])
    retained = frame[frame["evaluation_scope"] == "retained"].groupby(KEYS, sort=False)
    summary = pd.DataFrame({
        "networks_with_reliable_cutoff": retained["recall"].count(),
        "retained_recall": retained["recall"].mean(),
        "worst_retained_network_recall": retained["recall"].min(),
        "retained_recall_at_exact_test_rate": retained["recall_at_exact_test_rate"].mean(),
        "retained_false_alarm_rate": retained["false_alarm_rate"].mean(),
    })
    summary["retained_false_alerts_per_million_benign"] = (
        1e6 * summary["retained_false_alarm_rate"]
    )
    if "by_attack_type" in tables:
        types = tables["by_attack_type"]
        types = types[types["counted"] & (types["evaluation_scope"] == "retained")]
        summary["retained_attack_type_recall"] = types.groupby(KEYS)["recall"].mean()
        summary["retained_rare_attack_recall"] = (
            types[types["is_rare"]].groupby(KEYS)["recall"].mean()
        )
    forgotten = frame[frame["evaluation_scope"] == "forgotten"].set_index(KEYS)
    summary["forgotten_recall"] = forgotten["recall"]
    summary["forgotten_false_alarm_rate"] = forgotten["false_alarm_rate"]

    gold = summary.xs(RETRAINED, level="model")
    for column in [name for name in summary if name != "networks_with_reliable_cutoff"]:
        reference = gold[column].reindex(summary.index.droplevel("model")).to_numpy()
        summary[f"{column}_minus_retrained"] = summary[column] - reference
    summary = summary.reset_index()
    return {
        "summary": summary,
        "summary_aggregated": aggregate_across_seeds(
            summary, ["architecture", "forgotten_domain", "model", "operating_point"],
            overall="forgotten_domain",
        ),
    }


def run_false_alarms(run_dir: str | Path | FinishedRun, *, device: str | None = None) -> Path:
    """Measure every saved model of a run at fixed false-alarm rates."""

    run = FinishedRun.open(run_dir, device)

    def work(architecture: str, seed: int):
        return lambda folder: _measure_all(run, architecture, seed)

    return run_stage(
        run,
        STAGE,
        {
            "target_rates": TARGET_RATES,
            "min_expected_alarms": MIN_EXPECTED_ALARMS,
            "rare_share_of_training_attacks": RARE_SHARE,
            "min_test_flows_per_attack_type": MIN_TYPE_FLOWS,
        },
        {f"{a}/seed_{s}": work(a, s) for a, s in run.models},
        _summarize,
    )
