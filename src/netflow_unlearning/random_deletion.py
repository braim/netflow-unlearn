"""Optional stage: is deleting a whole network harder than deleting random flows?

For every network, the same number of training flows is deleted in other ways:

* ``random``: flows drawn from all networks together;
* ``class-matched``: the same, with as many benign and attack flows as the
  network has;
* ``conversations`` (opt-in): whole conversations drawn from all networks. When
  single flows are deleted, similar flows of the same conversation usually stay
  in the training data; this control removes them together.

Every deletion gets its own model retrained from the same initial weights. All
deletions are judged on the same test flows: those of the *other* networks. The
whole-network side is read from the main run.

Two measures are fixed in advance, both as absolute distance from retraining:
F1 on the other networks, and membership-inference AUC on the deleted flows.

A retrained model of a random deletion also sees its flows in newly shuffled
batches, while whole-network retraining keeps the original batches of the other
networks. That extra noise can make random deletion look harder, never easier.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import DomainSplit
from .experiment import _safe_name, _save_checkpoint, _scenario_seed
from .stage import (
    ORIGINAL,
    RETRAINED,
    Evaluator,
    FinishedRun,
    Outcome,
    Rows,
    aggregate_across_seeds,
    is_divergence,
    run_stage,
)
from .training import train_model
from .unlearning import FISHER_KINDS, prepare_fisher, run_method
from .utils import log_step

STAGE = "random_deletion"
WHOLE = "whole-network"
CONTROLS = ("random", "class-matched", "conversations")
DEFAULT_CONTROLS = CONTROLS[:2]
DELETED = "deleted-flows"
PRIMARY = ("abs_f1_gap", "abs_mia_auc_gap")

Method = tuple[str, str, dict[str, float]]


def select_methods(config: ExperimentConfig, labels: Sequence[str] | None = None) -> list[Method]:
    """One method per family, or ``labels``.

    Rollback is impossible here: its update log is kept per network, not per
    flow. Canonical SSD runs at DC-SSD's threshold, as in the sequential stage.
    """

    usable = [
        method
        for method in config.unlearning.expanded_methods()
        if method[1] not in {"rollback_repair", "retain_finetune_timed"}
    ]
    if labels:
        unknown = set(labels) - {label for label, _, _ in usable}
        if unknown:
            raise ValueError(
                f"Not usable here: {sorted(unknown)}; "
                f"choose from {[label for label, _, _ in usable]}"
            )
        return [method for method in usable if method[0] in set(labels)]
    alpha = config.unlearning.dc_ssd_alpha
    return [
        (label, base, overrides)
        for label, base, overrides in usable
        if label in {"retain_finetune", "dc_ssd", "scrub_r"}
        or (
            base == "ssd_canonical"
            and overrides.get("alpha", config.unlearning.ssd_alpha) == alpha
        )
    ]


def draw_deletion(
    domains: Mapping[str, DomainSplit], target: str, control: str, seed: int
) -> dict[str, np.ndarray]:
    """Mark training flows to delete in every network, as many as ``target`` has.

    A draw that would leave some network without both classes is repeated.
    """

    wanted = domains[target].y_train
    labels = np.concatenate([split.y_train for split in domains.values()])
    sizes = [len(split.y_train) for split in domains.values()]
    network = np.repeat(np.arange(len(sizes)), sizes)
    if control == "conversations":
        groups = np.concatenate([
            np.char.add(f"{number}|", np.asarray(split.train_group_ids, dtype=str))
            for number, split in enumerate(domains.values())
        ])
        _, group, group_sizes = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    for _ in range(100):
        marked = np.zeros(len(labels), dtype=bool)
        if control == "random":
            marked[rng.choice(len(labels), len(wanted), replace=False)] = True
        elif control == "class-matched":
            for label in (0, 1):
                rows = np.flatnonzero(labels == label)
                marked[rng.choice(rows, np.sum(wanted == label), replace=False)] = True
        elif control == "conversations":
            taken = np.zeros(len(group_sizes), dtype=bool)
            room = len(wanted)
            for index in rng.permutation(len(group_sizes)):
                if group_sizes[index] <= room:
                    taken[index] = True
                    room -= group_sizes[index]
            marked = taken[group]
        else:
            raise ValueError(f"Unknown control {control!r}; choose from {CONTROLS}")
        kept = np.bincount((2 * network + labels)[~marked], minlength=2 * len(sizes))
        if kept.min() >= 2:
            parts = np.split(marked, np.cumsum(sizes)[:-1])
            return dict(zip(domains, parts, strict=True))
    raise ValueError(f"No {control} deletion of {len(wanted)} flows keeps every network usable")


def _similar_held_out(
    domains: Mapping[str, DomainSplit],
    deleted: Mapping[str, np.ndarray],
    part: str,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Held-out rows with the network and class mix of the deleted flows.

    The scarcest network-class cell limits how many rows can be used, except
    cells with under 1% of the deleted flows, which simply use what they have.
    """

    counts = {}
    available = {}
    for name, split in domains.items():
        for label in (0, 1):
            counts[name, label] = int(np.sum(split.y_train[deleted[name]] == label))
            available[name, label] = np.flatnonzero(getattr(split, f"y_{part}") == label)
    total = sum(counts.values())
    ratio = min(
        len(available[cell]) / count for cell, count in counts.items() if count > 0.01 * total
    )
    return {
        name: np.sort(np.concatenate([
            rng.choice(
                available[name, label],
                min(len(available[name, label]), round(ratio * counts[name, label])),
                replace=False,
            )
            for label in (0, 1)
        ]))
        for name in domains
    }


def apply_deletion(
    domains: Mapping[str, DomainSplit], deleted: Mapping[str, np.ndarray], seed: int
) -> dict[str, DomainSplit]:
    """Move the marked flows out of their networks into a domain of their own."""

    rng = np.random.default_rng([seed, 1])
    chosen = {
        "train": {name: np.flatnonzero(deleted[name]) for name in domains},
        "val": _similar_held_out(domains, deleted, "val", rng),
        "test": _similar_held_out(domains, deleted, "test", rng),
    }

    def gather(part: str, attribute: str) -> np.ndarray:
        return np.concatenate([
            getattr(split, attribute)[chosen[part][name]] for name, split in domains.items()
        ])

    removed = DomainSplit(
        name=DELETED,
        **{f"{axis}_{part}": gather(part, f"{axis}_{part}") for axis in "xy" for part in chosen},
        **{f"{part}_indices": gather(part, f"{part}_indices") for part in chosen},
    )
    remaining = {
        name: replace(
            split,
            x_train=split.x_train[~deleted[name]],
            y_train=split.y_train[~deleted[name]],
            train_indices=split.train_indices[~deleted[name]],
            train_record_ids=None,
            train_group_ids=None,
        )
        for name, split in domains.items()
    }
    return {**remaining, DELETED: removed}


def _row(
    base: Mapping[str, object],
    mine: Outcome | None,
    gold: Outcome,
    others: Sequence[str],
) -> dict[str, object]:
    """Distance of one model from the retrained model of the same deletion."""

    row: dict[str, object] = {**base, "status": "ok" if mine else "diverged"}
    f1 = mine.macro(others, "f1_attack") if mine else math.nan
    f1_gap = f1 - gold.macro(others, "f1_attack")
    mia_gap = mine.mia_auc - gold.mia_auc if mine else math.nan
    row.update({
        "f1": f1,
        "retrained_f1": gold.macro(others, "f1_attack"),
        "f1_gap": f1_gap,
        "abs_f1_gap": abs(f1_gap),
        "mia_auc": mine.mia_auc if mine else math.nan,
        "retrained_mia_auc": gold.mia_auc,
        "mia_auc_gap": mia_gap,
        "abs_mia_auc_gap": abs(mia_gap),
        "abs_roc_auc_gap": (
            abs(mine.macro(others, "roc_auc") - gold.macro(others, "roc_auc"))
            if mine else math.nan
        ),
        "js_from_retrained": mine.js_divergence(gold, others) if mine else math.nan,
        "deleted_flows_js_from_retrained": (
            mine.deleted_js_divergence(gold) if mine else math.nan
        ),
    })
    return row


def _whole_network(
    run: FinishedRun, methods: Sequence[Method], architecture: str, seed: int
) -> dict[str, Rows]:
    """The deletions of the main run, measured exactly like the controls."""

    rows: Rows = []
    for target, split in run.domains.items():
        evaluate = Evaluator(run, architecture, seed, target, split)
        others = [name for name in run.domains if name != target]
        gold = evaluate(run.state(architecture, seed, target, RETRAINED))
        for label in [ORIGINAL, *(label for label, _, _ in methods)]:
            base = {
                "architecture": architecture, "seed": seed, "forgotten_domain": target,
                "deletion": WHOLE, "method": label,
                "deleted_flows": len(split.y_train),
                "deleted_attack_share": float(split.y_train.mean()),
                "deleted_share_from_this_network": 1.0,
            }
            outcome = evaluate(run.state(architecture, seed, target, label))
            rows.append(_row(base, outcome, gold, others))
    return {"by_deletion": rows}


def _control(
    run: FinishedRun,
    methods: Sequence[Method],
    architecture: str,
    seed: int,
    target: str,
    control: str,
    folder: Path,
) -> dict[str, Rows]:
    """Delete other flows instead of ``target``, retrain, and run every method."""

    config, device = run.config, run.device
    draw = _scenario_seed(seed, target, f"deletion|{control}")
    deleted = draw_deletion(run.domains, target, control, draw)
    data = apply_deletion(run.domains, deleted, draw)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "deleted_rows.npz",
        **{
            _safe_name(name): split.train_indices[deleted[name]]
            for name, split in run.domains.items()
        },
    )
    count = len(data[DELETED].y_train)
    others = [name for name in run.domains if name != target]
    base = {
        "architecture": architecture, "seed": seed, "forgotten_domain": target,
        "deletion": control,
        "deleted_flows": count,
        "deleted_attack_share": float(data[DELETED].y_train.mean()),
        "deleted_share_from_this_network": float(deleted[target].sum() / count),
    }
    payload = run.original(architecture, seed)
    original = payload["state_dict"]
    evaluate = Evaluator(
        run, architecture, seed, target, data[DELETED], f"mia-sample|{control}"
    )
    model = run.new_model(architecture, seed, payload["initial_state_dict"])
    retrained = train_model(
        model, data, config.training, device, seed, domain_names=list(run.domains),
        deterministic=config.runtime.deterministic,
    )
    _save_checkpoint(folder / "retrained_gold.pt", retrained.state_dict, base)
    gold = evaluate(retrained.state_dict)
    rows = [_row({**base, "method": ORIGINAL}, evaluate(original), gold, others)]

    fishers: dict[str, object] = {}
    for method in methods:
        label, name, _ = method
        kind = FISHER_KINDS.get(name)
        if kind and kind not in fishers:
            fishers[kind], _ = prepare_fisher(
                kind, run.new_model(architecture, seed, original), data,
                config.unlearning, device,
            )
        outcome = None
        try:
            result = run_method(
                method, lambda: run.new_model(architecture, seed), original, DELETED, data,
                config.training, config.unlearning, device,
                _scenario_seed(seed, target, f"{name}|{control}"), fishers.get(kind),
            )
            outcome = evaluate(result.state_dict)
            _save_checkpoint(folder / f"{label}.pt", result.state_dict, {**base, "method": label})
        except (FloatingPointError, RuntimeError) as error:
            if not is_divergence(error):
                raise
            log_step(9, f"[{STAGE}] {label} diverged: {error}")
        rows.append(_row({**base, "method": label}, outcome, gold, others))
    return {"by_deletion": rows}


def _summarize(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Whole-network deletion minus each control, on the measures fixed in advance."""

    rows = tables["by_deletion"]
    keys = ["architecture", "seed", "forgotten_domain", "method"]
    whole = rows[rows["deletion"] == WHOLE].set_index(keys)[list(PRIMARY)]
    compared = rows.loc[
        rows["deletion"] != WHOLE, [*keys, "deletion", "status", *PRIMARY]
    ].rename(columns={"deletion": "control"})
    matching = whole.loc[pd.MultiIndex.from_frame(compared[keys])]
    for measure in PRIMARY:
        control = compared.pop(measure)
        compared[f"whole_network_{measure}"] = matching[measure].to_numpy()
        compared[f"control_{measure}"] = control
        compared[f"extra_{measure}"] = compared[f"whole_network_{measure}"] - control
    return {
        "by_deletion_aggregated": aggregate_across_seeds(
            rows, ["architecture", "forgotten_domain", "deletion", "method"],
            overall="forgotten_domain",
        ),
        "whole_vs_control": compared,
        "whole_vs_control_aggregated": aggregate_across_seeds(
            compared, ["architecture", "forgotten_domain", "control", "method"],
            overall="forgotten_domain",
        ),
    }


def describe_cost(config: ExperimentConfig, controls: Sequence[str] = DEFAULT_CONTROLS) -> str:
    count = (
        len(controls) * len(config.data.datasets)
        * len(config.models.architectures) * len(config.training.seeds)
    )
    return f"random-deletion adds {count} retrainings, each followed by the methods"


def run_random_deletion(
    run_dir: str | Path | FinishedRun,
    *,
    controls: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    device: str | None = None,
) -> Path:
    """Compare whole-network deletion with random deletions of the same size."""

    run = FinishedRun.open(run_dir, device)
    controls = list(controls or DEFAULT_CONTROLS)
    unknown = set(controls) - set(CONTROLS)
    if unknown:
        raise ValueError(f"Unknown controls {sorted(unknown)}; choose from {CONTROLS}")
    chosen = select_methods(run.config, methods)
    print(describe_cost(run.config, controls))

    def whole(architecture: str, seed: int):
        return lambda folder: _whole_network(run, chosen, architecture, seed)

    def other(architecture: str, seed: int, target: str, control: str):
        return lambda folder: _control(
            run, chosen, architecture, seed, target, control, folder
        )

    units = {}
    for architecture, seed in run.models:
        place = f"{architecture}/seed_{seed}"
        units[f"{place}/{WHOLE}"] = whole(architecture, seed)
        for dataset in run.config.data.datasets:
            for control in controls:
                units[f"{place}/{control}_as_{_safe_name(dataset.name)}"] = other(
                    architecture, seed, dataset.name, control
                )
    return run_stage(
        run,
        STAGE,
        {"controls": controls, "methods": [label for label, _, _ in chosen]},
        units,
        _summarize,
    )
