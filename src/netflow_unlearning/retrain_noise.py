"""Optional stage: how much do two retrained models differ from each other?

Retraining twice with different seeds never gives the same model. That natural
difference is the yardstick here: a method whose distance from retraining is no
larger than the distance between two retrainings is as close as one can ask.

All seeds of a run share the same data and splits, so the saved retrained models
can be compared directly and nothing has to be trained.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import pandas as pd

from .evaluation import linear_cka, prediction_similarity
from .experiment import _feature_state
from .stage import (
    ALL_DOMAINS,
    RETRAINED,
    Evaluator,
    FinishedRun,
    Rows,
    run_stage,
)

STAGE = "retrain_noise"
SCENARIO = ["architecture", "forgotten_domain"]


def _compare_retrainings(run: FinishedRun, architecture: str, forgotten: str) -> dict[str, Rows]:
    """Every pair of seeds, with the columns of ``all_gold_similarity.csv``."""

    seeds = run.config.training.seeds
    states = {seed: run.state(architecture, seed, forgotten, RETRAINED) for seed in seeds}
    features = {
        seed: _feature_state(
            architecture, state, run.prepared.input_dim, run.config.models, run.domains,
            list(run.domains), run.device, run.config.training.batch_size * 4,
        )
        for seed, state in states.items()
    }
    similarity: Rows = []
    membership: Rows = []
    for left, right in combinations(seeds, 2):
        base = {
            "architecture": architecture, "forgotten_domain": forgotten,
            "seed": left, "other_seed": right,
        }
        # Both models are audited on the same flows, as in the main run.
        evaluate = Evaluator(run, architecture, left, forgotten, run.domains[forgotten])
        one, other = evaluate(states[left]), evaluate(states[right])
        for name in run.domains:
            similarity.append({
                **base,
                "evaluation_domain": name,
                "evaluation_scope": "forgotten" if name == forgotten else "retained",
                **prediction_similarity(one.probabilities[name], other.probabilities[name]),
                "linear_cka_to_retrained": linear_cka(features[left][name], features[right][name]),
                "f1_gap_to_retrained": one.metrics[name]["f1_attack"]
                - other.metrics[name]["f1_attack"],
                "roc_auc_gap_to_retrained": one.metrics[name]["roc_auc"]
                - other.metrics[name]["roc_auc"],
            })
        membership.append({**base, "mia_auc_gap_to_retrained": one.mia_auc - other.mia_auc})
    return {"pair_similarity": similarity, "pair_membership": membership}


def _distances(
    similarity: pd.DataFrame, membership: pd.DataFrame, keys: Sequence[str]
) -> pd.DataFrame:
    """One row per comparison and one column per measure; 0 means identical."""

    keys = list(keys)
    table = (
        similarity.groupby([*keys, "evaluation_scope"])[[
            "f1_gap_to_retrained",
            "roc_auc_gap_to_retrained",
            "prediction_agreement",
            "mean_jensen_shannon_divergence",
            "linear_cka_to_retrained",
        ]]
        .mean()
        .unstack()
    )
    output = {}
    for scope in ("retained", "forgotten"):
        output[f"{scope}_abs_f1_gap"] = table["f1_gap_to_retrained", scope].abs()
        output[f"{scope}_abs_roc_auc_gap"] = table["roc_auc_gap_to_retrained", scope].abs()
        output[f"{scope}_disagreement"] = 1.0 - table["prediction_agreement", scope]
        output[f"{scope}_js_divergence"] = table["mean_jensen_shannon_divergence", scope]
        output[f"{scope}_one_minus_cka"] = 1.0 - table["linear_cka_to_retrained", scope]
    output["abs_mia_auc_gap"] = (
        membership.set_index(keys)["mia_auc_gap_to_retrained"].abs()
    )
    return pd.DataFrame(output).rename_axis(columns="measure")


def _with_overall(distances: pd.DataFrame, repeat: Sequence[str]) -> pd.DataFrame:
    """Add the mean over forgotten domains, taken within each repetition."""

    frame = distances.reset_index()
    values = list(distances.columns)
    keys = ["architecture", *repeat]
    overall = frame.groupby(keys, sort=False)[values].mean().reset_index()
    overall["forgotten_domain"] = ALL_DOMAINS
    return pd.concat([overall, frame], ignore_index=True)


def _summarize(run: FinishedRun, tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Set each method's distance from retraining against the natural difference."""

    pairs = _with_overall(
        _distances(
            tables["pair_similarity"], tables["pair_membership"],
            [*SCENARIO, "seed", "other_seed"],
        ),
        ["seed", "other_seed"],
    )
    measures = [
        name for name in pairs if name not in {*SCENARIO, "seed", "other_seed"}
    ]
    noise = pairs.groupby(SCENARIO, sort=False)[measures]
    mean, largest = noise.mean(), noise.max()

    similarity = pd.read_csv(run.path / "all_gold_similarity.csv").rename(
        columns={"candidate_model": "method"}
    )
    membership = pd.read_csv(run.path / "all_membership_inference.csv").rename(
        columns={"model": "method"}
    )
    membership = membership[membership["method"] != RETRAINED]
    methods = _with_overall(
        _distances(similarity, membership, [*SCENARIO, "method", "seed"]),
        ["method", "seed"],
    )
    rows: Rows = []
    for (architecture, forgotten, method), group in methods.groupby(
        [*SCENARIO, "method"], sort=False
    ):
        for measure in measures:
            distance = float(group[measure].mean())
            natural = float(mean.loc[(architecture, forgotten), measure])
            rows.append({
                "architecture": architecture,
                "forgotten_domain": forgotten,
                "method": method,
                "measure": measure,
                "distance_from_retraining": distance,
                "distance_between_retrainings": natural,
                "largest_distance_between_retrainings": float(
                    largest.loc[(architecture, forgotten), measure]
                ),
                "times_natural_difference": (
                    distance / natural if natural > 0 else float("nan")
                ),
            })
    return {"retraining_pairs": pairs, "method_vs_noise": pd.DataFrame(rows)}


def run_retrain_noise(run_dir: str | Path | FinishedRun, *, device: str | None = None) -> Path:
    """Compare the retrained models of all seeds; needs at least two seeds."""

    run = FinishedRun.open(run_dir, device)
    seeds = run.config.training.seeds
    if len(seeds) < 2:
        raise ValueError("Comparing retrained models needs a run with at least two seeds")

    def work(architecture: str, forgotten: str):
        return lambda folder: _compare_retrainings(run, architecture, forgotten)

    names = [dataset.name for dataset in run.config.data.datasets]
    return run_stage(
        run,
        STAGE,
        {"seeds": seeds},
        {
            f"{architecture}/scenario_{number}": work(architecture, name)
            for architecture in run.config.models.architectures
            for number, name in enumerate(names, start=1)
        },
        lambda tables: _summarize(run, tables),
    )
