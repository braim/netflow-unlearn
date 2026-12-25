"""Optional stage: why does dampening weights hurt the networks that stay?

SSD-type methods shrink the weights that matter most to the deleted network. If
those weights also serve the other networks, shrinking them must hurt everyone.
Starting from the saved dampened model, three tests check that explanation:

* ``shuffled``: shrink as many weights, as strongly and of similar size, but
  randomly chosen ones. Does the choice of weights matter at all?
* ``protect_shared`` / ``protect_random``: leave alone the chosen weights that
  matter most to the remaining networks, or equally many random ones per tensor.
* ``restore_layer``: put back one layer at a time. Where is the damage?

Dampening is a single step, so leaving weights alone and putting them back
afterwards give the same model. Every test also reports how much forgetting it
gives up, because recovered utility alone would prove little.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ExperimentConfig
from .stage import (
    ORIGINAL,
    RETRAINED,
    Evaluator,
    FinishedRun,
    Outcome,
    Rows,
    aggregate_across_seeds,
    run_stage,
)
from .experiment import _scenario_seed
from .training import TensorState
from .unlearning import prepare_fisher

STAGE = "weight_tests"
PROTECTED_SHARES = (0.10, 0.25, 0.50)
DRAWS = 5  # repetitions of every random choice
SIZE_GROUP = 20  # weights are shuffled among about this many of similar size
MIN_DAMAGE = 0.02  # a smaller F1 loss is too small to express recovery as a share


def flatten(state: Mapping[str, torch.Tensor]) -> np.ndarray:
    return np.concatenate([value.detach().cpu().numpy().ravel() for value in state.values()])


def unflatten(vector: np.ndarray, like: Mapping[str, torch.Tensor]) -> TensorState:
    output: TensorState = {}
    start = 0
    for name, value in like.items():
        stop = start + value.numel()
        part = torch.from_numpy(vector[start:stop].copy())
        output[name] = part.reshape(value.shape).to(value.dtype)
        start = stop
    return output


def layer_name(parameter: str) -> str:
    """The layer a reader would recognise, e.g. ``hidden layer 2``."""

    parts = parameter.split(".")
    if parts[0] == "encoder":  # MLP blocks: linear, normalisation, GELU, dropout
        return f"hidden layer {int(parts[1]) // 4 + 1}"
    if parts[0] == "transformer":
        return f"transformer layer {int(parts[2]) + 1}"
    if parts[0] in {"final_token_norm", "encoder_out"}:
        return "output projection"
    return parts[0]


def shuffle_dampening(
    weights: np.ndarray, dampened: np.ndarray, tensor: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Give the same shrink factors to random weights of similar size.

    Within a tensor, weights are sorted by size and factors are permuted among
    neighbours. The number of changed weights and their factors stay identical.
    """

    factor = np.ones_like(weights)
    nonzero = weights != 0
    factor[nonzero] = dampened[nonzero] / weights[nonzero]
    by_size = np.lexsort((np.abs(weights), tensor))  # tensor by tensor, smallest first
    lengths = np.bincount(tensor)
    position = np.concatenate([np.arange(length) for length in lengths])
    last_group = np.maximum(lengths // SIZE_GROUP, 1)[tensor[by_size]] - 1
    group = np.minimum(position // SIZE_GROUP, last_group)
    shuffled = np.lexsort((rng.random(len(weights)), group, tensor[by_size]))
    factor[by_size] = factor[by_size[shuffled]]
    return weights * factor


def explains_selection(changed: np.ndarray, deleted: np.ndarray, threshold: np.ndarray) -> bool:
    """Whether recomputed importance leads to the weights a saved model changed.

    Weights whose importance is only rounding noise are ignored. The Transformer
    has such weights: a bias on attention keys cannot affect any output.
    """

    size = np.maximum(deleted, threshold)
    wrong = (changed != (deleted > threshold)) & (size > 1e-6 * np.median(size))
    return bool(wrong.sum() <= max(1, 0.001 * len(changed)))


def restore(weights: np.ndarray, dampened: np.ndarray, rows: np.ndarray) -> np.ndarray:
    result = dampened.copy()
    result[rows] = weights[rows]
    return result


def variants(
    weights: np.ndarray,
    dampened: np.ndarray,
    importance: np.ndarray,
    tensor: np.ndarray,
    layers: Sequence[str],
    seed: int,
) -> Iterator[tuple[str, str, int, np.ndarray]]:
    """Yield (test, setting, draw, weights) for every intervention."""

    rng = np.random.default_rng(seed)
    changed = np.flatnonzero(weights != dampened)
    for draw in range(DRAWS):
        yield "shuffled", "", draw, shuffle_dampening(weights, dampened, tensor, rng)
    by_importance = changed[np.argsort(-importance[changed], kind="stable")]
    for share in PROTECTED_SHARES:
        setting = f"{share:.0%}"
        shared = by_importance[: round(share * len(changed))]
        yield "protect_shared", setting, 0, restore(weights, dampened, shared)
        per_tensor = np.bincount(tensor[shared], minlength=int(tensor.max()) + 1)
        for draw in range(DRAWS):
            chosen = [
                rng.choice(changed[tensor[changed] == number], count, replace=False)
                for number, count in enumerate(per_tensor)
                if count
            ]
            rows = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
            yield "protect_random", setting, draw, restore(weights, dampened, rows)
    names = np.asarray(layers)
    for layer in dict.fromkeys(layers):
        rows = changed[names[changed] == layer]
        yield "restore_layer", layer, 0, restore(weights, dampened, rows)


def _row(
    base: Mapping[str, object],
    change: np.ndarray,
    mine: Outcome,
    before: Outcome,
    damaged: Outcome,
    gold: Outcome,
    retained: Sequence[str],
    forgotten: str,
) -> dict[str, object]:
    score = mine.macro(retained, "f1_attack")
    lost = before.macro(retained, "f1_attack") - damaged.macro(retained, "f1_attack")
    return {
        **base,
        "changed_weights_fraction": float(np.mean(change != 0)),
        "weight_change_l2": float(np.linalg.norm(change.astype(np.float64))),
        "retained_f1": score,
        "retained_f1_lost": before.macro(retained, "f1_attack") - score,
        "share_of_lost_f1_recovered": (
            (score - damaged.macro(retained, "f1_attack")) / lost
            if lost >= MIN_DAMAGE else math.nan
        ),
        "retained_roc_auc": mine.macro(retained, "roc_auc"),
        "forgotten_f1": mine.metrics[forgotten]["f1_attack"],
        "forgotten_js_from_retrained": mine.js_divergence(gold, [forgotten]),
        "abs_mia_auc_gap": abs(mine.mia_auc - gold.mia_auc),
    }


def _run_tests(
    run: FinishedRun, methods: Sequence[str], architecture: str, seed: int
) -> dict[str, Rows]:
    config = run.config.unlearning
    original = run.original(architecture, seed)["state_dict"]
    weights = flatten(original)
    sizes = [value.numel() for value in original.values()]
    tensor = np.repeat(np.arange(len(sizes)), sizes)
    layers = np.repeat([layer_name(name) for name in original], sizes)
    model = run.new_model(architecture, seed, original)
    bank, _ = prepare_fisher("balanced", model, run.domains, config, run.device)
    fisher = {name: flatten(estimate.values) for name, estimate in bank.items()}

    results: Rows = []
    selection: Rows = []
    for forgotten in run.domains:
        retained = [name for name in run.domains if name != forgotten]
        importance = np.mean([fisher[name] for name in retained], axis=0)
        evaluate = Evaluator(run, architecture, seed, forgotten, run.domains[forgotten])
        gold = evaluate(run.state(architecture, seed, forgotten, RETRAINED))
        before = evaluate(original)
        for method in methods:
            dampened = flatten(run.state(architecture, seed, forgotten, method))
            changed = weights != dampened
            if (
                method == "dc_ssd"
                and config.dc_ssd_reference == "mean"
                and not explains_selection(
                    changed, fisher[forgotten], config.dc_ssd_alpha * importance
                )
            ):
                raise RuntimeError(
                    f"{architecture} seed {seed} without {forgotten}: recomputed "
                    "importance does not explain the saved DC-SSD model"
                )
            base = {
                "architecture": architecture, "seed": seed,
                "forgotten_domain": forgotten, "method": method,
            }
            for layer in ["ALL", *dict.fromkeys(layers)]:
                part = np.ones(len(weights), bool) if layer == "ALL" else layers == layer
                selection.append({
                    **base,
                    "layer": layer,
                    "weights": int(part.sum()),
                    "changed_fraction": float(changed[part].mean()),
                    # Above changed_fraction = the choice falls on weights the
                    # remaining networks rely on more than on an average weight.
                    "share_of_retained_importance_changed": float(
                        importance[part & changed].sum() / importance[part].sum()
                    ),
                })
            damaged = evaluate(unflatten(dampened, original))
            compared = (before, damaged, gold, retained, forgotten)
            for test, vector, outcome in (
                (ORIGINAL, weights, before), ("dampened", dampened, damaged),
            ):
                results.append(_row(
                    {**base, "test": test, "setting": "", "draw": 0},
                    vector - weights, outcome, *compared,
                ))
            for test, setting, draw, vector in variants(
                weights, dampened, importance, tensor, layers,
                _scenario_seed(seed, forgotten, f"weight-tests|{method}"),
            ):
                # If the method changed nothing, every variant is the same model.
                outcome = (
                    evaluate(unflatten(vector, original)) if changed.any() else damaged
                )
                results.append(_row(
                    {**base, "test": test, "setting": setting, "draw": draw},
                    vector - weights, outcome, *compared,
                ))
    return {"weight_tests": results, "selection": selection}


def default_methods(config: ExperimentConfig) -> list[str]:
    """DC-SSD, and the published SSD at the same threshold, if the run has them."""

    alpha = config.unlearning.dc_ssd_alpha
    return [
        label
        for label, base, overrides in config.unlearning.expanded_methods()
        if label == "dc_ssd"
        or (
            base == "ssd_canonical"
            and overrides.get("alpha", config.unlearning.ssd_alpha) == alpha
        )
    ]


def _summarize(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    results = tables["weight_tests"].fillna({"setting": ""})
    return {
        "weight_tests_aggregated": aggregate_across_seeds(
            results.drop(columns="draw"),
            ["architecture", "forgotten_domain", "method", "test", "setting"],
            overall="forgotten_domain",
        ),
        "selection_aggregated": aggregate_across_seeds(
            tables["selection"], ["architecture", "forgotten_domain", "method", "layer"],
            overall="forgotten_domain",
        ),
    }


def run_weight_tests(run_dir: str | Path | FinishedRun, *, device: str | None = None) -> Path:
    """Run the three tests on the saved dampened models of a run."""

    run = FinishedRun.open(run_dir, device)
    methods = default_methods(run.config)
    if not methods:
        raise ValueError("The run contains no dampening method to test")

    def work(architecture: str, seed: int):
        return lambda folder: _run_tests(run, methods, architecture, seed)

    return run_stage(
        run,
        STAGE,
        {"methods": methods, "protected_shares": PROTECTED_SHARES, "draws": DRAWS},
        {f"{a}/seed_{s}": work(a, s) for a, s in run.models},
        _summarize,
    )
