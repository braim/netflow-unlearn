"""Optional stage: deletion requests that arrive one after another.

Works from the checkpoints of a finished run, so it can be switched on later
and never touches the tables of the main experiment. Protocol:

* every method continues from its own previous output; the data, logged updates
  and Fisher caches of a deleted domain are unavailable from then on;
* every step is compared with a model retrained from scratch on exactly the
  remaining domains, and with an untouched "original" (no deletion) control;
* every earlier deletion is audited again after every later one;
* deletion orders form a Williams design, balancing position and carry-over;
* deleting the same domains in one joint request separates the cost of
  splitting a deletion into steps from the cost of deleting more data.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import ExperimentConfig
from .data import DomainSplit
from .evaluation import (
    audit_verdicts,
    classification_metrics,
    matched_membership_indices,
    membership_auc,
    prediction_similarity,
)
from .experiment import (
    _clear_accelerator,
    _delta_reconstruction_error,
    _predict_state,
    _safe_name,
    _save_checkpoint,
    _scenario_seed,
)
from .stage import (
    ORIGINAL,
    RETRAINED,
    FinishedRun,
    Rows,
    aggregate_across_seeds,
    is_divergence,
    load_checkpoint,
    run_stage,
)
from .training import (
    DomainDeltas,
    TensorState,
    TrainingResult,
    predict_proba,
    train_model,
)
from .unlearning import (
    FISHER_KINDS,
    MethodResult,
    prepare_fisher,
    run_method,
    run_rollback_repair,
)
from .utils import log_step

AUDIT_REGIME = "moderate"
UNIT_TABLES = (
    "step_metrics",
    "domain_metrics",
    "forgetting_reversal",
    "trajectory_summary",
    "sequential_vs_joint",
)

Method = tuple[str, str, dict[str, float]]


def deletion_orders(names: Sequence[str]) -> list[list[str]]:
    """Williams design: position-balanced, each ordered neighbour pair equally often."""

    count = len(names)
    first = [0]
    low, high = 1, count - 1
    while len(first) < count:
        first.append(low if len(first) % 2 else high)
        if len(first) % 2 == 0:
            low += 1
        else:
            high -= 1
    rows = [[(value + shift) % count for value in first] for shift in range(count)]
    if count % 2:
        rows += [row[::-1] for row in rows]
    return [[names[index] for index in row] for row in rows]


def select_methods(
    config: ExperimentConfig, labels: Sequence[str] | None, sweeps: bool
) -> list[Method]:
    """Default: every main method, plus canonical SSD at DC-SSD's threshold.

    The published alpha=10 is a structural no-op for whole-domain deletion, so
    on its own it would make canonical SSD a strawman. Matching DC-SSD's alpha
    is a rule fixed in advance, not a choice made after seeing results.
    Time-matched fine-tuning belongs to the main run, where SCRUB+R is timed.
    """

    expanded = [
        method
        for method in config.unlearning.expanded_methods()
        if method[1] != "retain_finetune_timed"
    ]
    if labels:
        known = {label for label, _, _ in expanded}
        unknown = set(labels) - known
        if unknown:
            raise ValueError(
                f"Not part of this run: {sorted(unknown)}; available: {sorted(known)}"
            )
        return [item for item in expanded if item[0] in set(labels)]
    if sweeps:
        return expanded
    matched = config.unlearning.dc_ssd_alpha
    return [
        item
        for item in expanded
        if not item[2]
        or (item[1] == "ssd_canonical" and item[2].get("alpha") == matched)
    ]


def make_plan(
    config: ExperimentConfig,
    depth: int | None = None,
    methods: Sequence[str] | None = None,
    sweeps: bool = False,
) -> dict[str, object]:
    """Validate a request before any compute is spent and describe its size."""

    names = [dataset.name for dataset in config.data.datasets]
    steps = len(names) - 1 if depth is None else depth
    if not 2 <= steps <= len(names) - 1:
        raise ValueError(
            f"Sequence depth must be between 2 and {len(names) - 1} for "
            f"{len(names)} domains, got {steps}"
        )
    chosen = select_methods(config, methods, sweeps)
    orders = [order[:steps] for order in deletion_orders(names)]
    sets = {frozenset(order[:size]) for order in orders for size in range(1, steps + 1)}
    return {
        "depth": steps,
        "orders": orders,
        "methods": [label for label, _, _ in chosen],
        "deletion_sets": len(sets),
        "multi_domain_retrainings_per_model": sum(len(item) > 1 for item in sets),
        "models": len(config.models.architectures) * len(config.training.seeds),
    }


def describe_plan(plan: Mapping[str, object]) -> str:
    return (
        f"Sequential stage: {plan['depth']} deletions in a row, "
        f"{len(plan['orders'])} orders, methods {plan['methods']}, at least "
        f"{plan['multi_domain_retrainings_per_model'] * plan['models']} extra "
        "from-scratch retrainings"
    )


@dataclass
class _Evaluation:
    metrics: dict[str, dict[str, float]]
    probabilities: dict[str, np.ndarray]
    mia_auc: dict[str, float]


@dataclass
class _Reference:
    evaluation: _Evaluation
    seconds: float


@dataclass
class _Step:
    """Outcome of one deletion request for one method."""

    state: TensorState | None
    evaluation: _Evaluation | None
    online_seconds: float
    refresh_seconds: float
    status: str = "ok"
    diagnostics: dict[str, object] = field(default_factory=dict)


def merge_domains(name: str, parts: Sequence[DomainSplit]) -> DomainSplit:
    """Present several domains to the methods as one joint deletion request."""

    def joined(attribute: str) -> np.ndarray:
        return np.concatenate([getattr(part, attribute) for part in parts])

    return DomainSplit(
        name=name,
        **{
            f"{axis}_{split}": joined(f"{axis}_{split}")
            for axis in ("x", "y")
            for split in ("train", "val", "test")
        },
        **{
            f"{split}_indices": joined(f"{split}_indices")
            for split in ("train", "val", "test")
        },
    )


def _sum_deltas(states: Sequence[Mapping[str, torch.Tensor]]) -> TensorState:
    return {name: sum(state[name] for state in states) for name in states[0]}


class _Unit:
    """All sequences for one architecture and training seed."""

    def __init__(
        self,
        run: FinishedRun,
        architecture: str,
        seed: int,
        destination: Path,
        reuse_references: bool,
    ) -> None:
        self.run = run
        self.config = config = run.config
        self.domains = run.domains
        self.names = list(run.domains)
        self.input_dim = run.prepared.input_dim
        self.architecture = architecture
        self.seed = seed
        self.device = run.device
        self.source = run.folder(architecture, seed)
        self.destination = destination
        self.reuse_references = reuse_references
        self.batch_size = config.training.batch_size * 4

        payload = run.original(architecture, seed)
        self.original: TensorState = payload["state_dict"]
        self.initial: TensorState = payload["initial_state_dict"]
        self.deltas: DomainDeltas | None = payload.get("domain_deltas")
        self.membership = {
            name: matched_membership_indices(
                split.y_train,
                split.y_test,
                config.attack.max_samples_per_class,
                _scenario_seed(seed, name, "mia-sample"),
            )[:2]
            for name, split in self.domains.items()
        }
        self.references: dict[frozenset[str], _Reference] = {}
        self._original_fishers: dict[tuple[str, frozenset[str]], tuple] = {}
        self.original_evaluation = self.evaluate(self.original, self.names)

    def _model(self, state: Mapping[str, torch.Tensor] | None = None):
        return self.run.new_model(self.architecture, self.seed, state)

    def evaluate(
        self, state: Mapping[str, torch.Tensor], deleted: Sequence[str]
    ) -> _Evaluation:
        test, first_train = _predict_state(
            self.architecture, state, self.input_dim, self.config.models,
            self.domains, self.names, deleted[0], self.device, self.batch_size,
        )
        train = {deleted[0]: first_train}
        if len(deleted) > 1:
            model = self._model(state)
            for name in deleted[1:]:
                train[name] = predict_proba(
                    model, self.domains[name].x_train, self.device, self.batch_size
                )
            model.to("cpu")
        _clear_accelerator(self.device)
        return _Evaluation(
            metrics={
                name: classification_metrics(self.domains[name].y_test, test[name])
                for name in self.names
            },
            probabilities=test,
            mia_auc={
                name: self._membership_auc(name, train[name], test[name])
                for name in deleted
            },
        )

    def _membership_auc(
        self, name: str, train: np.ndarray, test: np.ndarray
    ) -> float:
        split = self.domains[name]
        members, nonmembers = self.membership[name]
        return membership_auc(
            split.y_train[members], train[members],
            split.y_test[nonmembers], test[nonmembers],
        )

    def reference(self, deleted: Sequence[str]) -> _Reference:
        """Model retrained from scratch without ``deleted``; order-independent."""

        key = frozenset(deleted)
        if key in self.references:
            return self.references[key]
        retained = [name for name in self.names if name not in key]
        saved = self.source / f"forget_{_safe_name(deleted[0])}" / "retrained_gold.pt"
        if len(key) == 1 and self.reuse_references:
            payload = load_checkpoint(saved)
            if payload["metadata"]["retained_domains"] != retained:
                raise RuntimeError(f"{saved}: unexpected retained domains")
            state = payload["state_dict"]
            seconds = float(payload["metadata"]["training"]["elapsed_seconds"])
        else:
            log_step(9, f"[sequence] retraining without {sorted(key)}")
            model = self._model(self.initial)
            result: TrainingResult = train_model(
                model, self.domains, self.config.training, self.device, self.seed,
                domain_names=retained, track_domain_deltas=False,
                deterministic=self.config.runtime.deterministic,
            )
            model.to("cpu")
            state, seconds = result.state_dict, result.elapsed_seconds
            _save_checkpoint(
                self.destination / f"retrained_without_{self._tag(key)}.pt", state,
                {"retained_domains": retained, "elapsed_seconds": seconds},
            )
        ordered = [name for name in self.names if name in key]
        self.references[key] = _Reference(self.evaluate(state, ordered), seconds)
        return self.references[key]

    def _tag(self, deleted) -> str:
        return "+".join(_safe_name(name) for name in self.names if name in deleted)

    def _fisher(
        self,
        kind: str,
        state: TensorState,
        domains: Mapping[str, DomainSplit],
    ) -> tuple[object, float]:
        """Fisher cache of the current model over currently available data.

        Methods starting from the same original model share the computation, but
        each is still charged its full cost.
        """

        key = (kind, frozenset(domains))
        if state is self.original and key in self._original_fishers:
            return self._original_fishers[key]
        model = self._model(state)
        output = prepare_fisher(
            kind, model, domains, self.config.unlearning, self.device
        )
        model.to("cpu")
        if state is self.original:
            self._original_fishers[key] = output
        return output

    def delete(
        self,
        method: Method,
        state: TensorState,
        target: str,
        domains: Mapping[str, DomainSplit],
        traces: DomainDeltas | None,
        history: Sequence[str],
    ) -> tuple[MethodResult, float, DomainDeltas | None]:
        """Serve one request using only ``domains``, which excludes past deletions."""

        label, base, _ = method
        config = self.config
        purpose = base if not history else f"{base}|after:{'|'.join(history)}"
        seed = _scenario_seed(self.seed, target, purpose)
        refresh = 0.0
        if base == "rollback_repair":
            if traces is None:
                raise RuntimeError("original.pt has no logged updates for rollback")
            repair: DomainDeltas = {}
            result = run_rollback_repair(
                self._model(), state, traces, target, domains, config.training,
                config.unlearning, self.device, seed, repair_deltas=repair,
            )
            traces = {
                name: _sum_deltas(
                    [trace, {k: v.cpu() for k, v in repair[name].items()}]
                    if name in repair
                    else [trace]
                )
                for name, trace in traces.items()
                if name != target
            }
        else:
            fisher = None
            if base in FISHER_KINDS:
                fisher, refresh = self._fisher(FISHER_KINDS[base], state, domains)
            # SCRUB's teacher is the current model: the untouched original would
            # teach earlier deletions back to the student.
            result = run_method(
                method, self._model, state, target, domains, config.training,
                config.unlearning, self.device, seed, fisher,
            )
        if any(not torch.isfinite(value).all() for value in result.state_dict.values()):
            raise FloatingPointError(f"{label} produced non-finite weights")
        result.diagnostics["is_identity_map"] = all(
            torch.equal(value, state[name]) for name, value in result.state_dict.items()
        )
        if traces is not None and config.unlearning.rollback_scale == 1.0:
            error = _delta_reconstruction_error(self.initial, result.state_dict, traces)
            if error["delta_reconstruction_relative_l2"] > 1e-4:
                raise RuntimeError(f"Rollback update log no longer adds up: {error}")
        _clear_accelerator(self.device)
        return result, refresh, traces

    def _attempt(self, method, state, target, domains, traces, history, deleted, tag):
        """Run and evaluate one request; numerical divergence is a result."""

        try:
            result, refresh, traces = self.delete(
                method, state, target, domains, traces, history
            )
            evaluation = self.evaluate(result.state_dict, deleted)
        except (FloatingPointError, RuntimeError) as error:
            if not is_divergence(error):
                raise
            log_step(9, f"[sequence] {method[0]} diverged: {error}")
            return _Step(None, None, math.nan, math.nan, "diverged"), None
        _save_checkpoint(
            self.destination / tag / f"{method[0]}.pt",
            result.state_dict,
            {"deleted": list(deleted), "method": method[0]},
        )
        return _Step(
            result.state_dict, evaluation, result.elapsed_seconds, refresh,
            diagnostics=result.diagnostics,
        ), traces

    def sequence(self, method: Method, order: Sequence[str]) -> list[_Step]:
        state = self.original
        traces = self.deltas if method[1] == "rollback_repair" else None
        steps: list[_Step] = []
        for index, target in enumerate(order):
            if steps and steps[-1].state is None:
                steps.append(_Step(None, None, math.nan, math.nan, "diverged_earlier"))
                continue
            history = list(order[:index])
            available = {
                name: split for name, split in self.domains.items() if name not in history
            }
            tag = "order_" + ">".join(_safe_name(name) for name in order[: index + 1])
            step, traces = self._attempt(
                method, state, target, available, traces, history,
                list(order[: index + 1]), tag.replace(">", "__then__"),
            )
            state = step.state
            steps.append(step)
        return steps

    def joint(self, method: Method, deleted: Sequence[str]) -> _Step:
        ordered = [name for name in self.names if name in set(deleted)]
        target = "+".join(ordered)
        domains = {
            name: split for name, split in self.domains.items() if name not in ordered
        }
        domains[target] = merge_domains(target, [self.domains[n] for n in ordered])
        traces = None
        if method[1] == "rollback_repair" and self.deltas is not None:
            traces = {n: self.deltas[n] for n in self.names if n not in ordered}
            traces[target] = _sum_deltas([self.deltas[n] for n in ordered])
        step, _ = self._attempt(
            method, self.original, target, domains, traces, [], ordered,
            f"joint_{self._tag(ordered)}",
        )
        return step


def _macro(evaluation: _Evaluation, names: Sequence[str], key: str) -> float:
    return float(np.mean([evaluation.metrics[name][key] for name in names]))


def _gaps(
    step: _Step, reference: _Reference, names: Sequence[str], deleted: Sequence[str]
) -> dict[str, object]:
    """Distance to retraining on retained data and on every deletion so far."""

    retained = [name for name in names if name not in deleted]
    gold = reference.evaluation
    row: dict[str, object] = {
        "status": step.status,
        "retrained_retained_macro_f1": _macro(gold, retained, "f1_attack"),
        "retrained_deleted_macro_f1": _macro(gold, deleted, "f1_attack"),
    }
    columns = (
        "retained_macro_f1", "retained_macro_roc_auc", "deleted_macro_f1",
        "retained_f1_gap", "deleted_f1_gap", "worst_abs_mia_auc_gap",
        "retained_js_divergence", "deleted_js_divergence",
    )
    if step.evaluation is None:
        row.update({column: math.nan for column in columns})
        row.update(audit_verdicts(math.nan, math.nan))
        return row
    mine = step.evaluation

    def divergence(scope: Sequence[str]) -> float:
        return float(np.mean([
            prediction_similarity(mine.probabilities[name], gold.probabilities[name])[
                "mean_jensen_shannon_divergence"
            ]
            for name in scope
        ]))

    values = (
        _macro(mine, retained, "f1_attack"),
        _macro(mine, retained, "roc_auc"),
        _macro(mine, deleted, "f1_attack"),
        _macro(mine, retained, "f1_attack") - row["retrained_retained_macro_f1"],
        _macro(mine, deleted, "f1_attack") - row["retrained_deleted_macro_f1"],
        max(abs(mine.mia_auc[name] - gold.mia_auc[name]) for name in deleted),
        divergence(retained),
        divergence(deleted),
    )
    row.update(zip(columns, values, strict=True))
    row.update(audit_verdicts(row["worst_abs_mia_auc_gap"], abs(row["retained_f1_gap"])))
    return row


def _first_step(steps: Sequence[bool]) -> int | None:
    return next((index for index, hit in enumerate(steps, start=1) if hit), None)


def _sequence_rows(
    base: Mapping[str, object],
    unit: _Unit,
    order: Sequence[str],
    label: str,
    steps: Sequence[_Step],
    tables: dict[str, list[dict[str, object]]],
) -> None:
    references = [unit.reference(order[: k + 1]) for k in range(len(order))]
    base = {**base, "order": " > ".join(order), "method": label}
    own_total = 0.0
    retraining_total = 0.0
    step_rows = []
    for index, (step, reference) in enumerate(zip(steps, references, strict=True)):
        deleted = list(order[: index + 1])
        request_seconds = step.online_seconds + step.refresh_seconds
        own_total += request_seconds
        retraining_total += reference.seconds
        row = {
            **base,
            "step": index + 1,
            "deleted_now": order[index],
            **_gaps(step, reference, unit.names, deleted),
            "online_seconds": step.online_seconds,
            "fisher_refresh_seconds": step.refresh_seconds,
            "request_seconds": request_seconds,
            "cumulative_seconds": own_total,
            "retraining_seconds": reference.seconds,
            "cumulative_retraining_seconds": retraining_total,
            "cumulative_speedup_vs_retraining": (
                retraining_total / own_total if own_total > 0 else math.nan
            ),
            "is_identity_map": step.diagnostics.get("is_identity_map"),
            "ssd_structural_noop": step.diagnostics.get("structural_noop"),
            "selected_parameter_fraction": step.diagnostics.get(
                "selected_parameter_fraction", math.nan
            ),
            "parameter_change_l2": step.diagnostics.get("parameter_change_l2", math.nan),
        }
        step_rows.append(row)
        if step.evaluation is None:
            continue
        for name in unit.names:
            measured = step.evaluation.metrics[name]
            gold = reference.evaluation.metrics[name]
            was_deleted = name in deleted
            tables["domain_metrics"].append({
                **base,
                "step": index + 1,
                "evaluation_domain": name,
                "scope": "deleted" if was_deleted else "retained",
                "deleted_at_step": deleted.index(name) + 1 if was_deleted else None,
                "f1_attack": measured["f1_attack"],
                "roc_auc": measured["roc_auc"],
                "accuracy": measured["accuracy"],
                "retrained_f1_attack": gold["f1_attack"],
                "retrained_roc_auc": gold["roc_auc"],
                "retrained_accuracy": gold["accuracy"],
                "mia_auc": (
                    step.evaluation.mia_auc[name] if was_deleted else math.nan
                ),
                "retrained_mia_auc": (
                    reference.evaluation.mia_auc[name] if was_deleted else math.nan
                ),
            })
    tables["step_metrics"].extend(step_rows)

    reversals = []
    for first in range(len(order) - 1):
        name = order[first]
        for later in range(first + 1, len(order)):
            before, after = steps[first].evaluation, steps[later].evaluation
            if before is None or after is None:
                continue
            gold_before = references[first].evaluation
            gold_after = references[later].evaluation

            def excess(read) -> float:
                return (read(after) - read(before)) - (read(gold_after) - read(gold_before))

            row = {
                **base,
                "deleted_domain": name,
                "deleted_at_step": first + 1,
                "checked_at_step": later + 1,
                "f1_change": after.metrics[name]["f1_attack"]
                - before.metrics[name]["f1_attack"],
                "f1_reversal": excess(lambda item: item.metrics[name]["f1_attack"]),
                "roc_auc_reversal": excess(lambda item: item.metrics[name]["roc_auc"]),
                "mia_auc_change": after.mia_auc[name] - before.mia_auc[name],
                "mia_auc_reversal": excess(lambda item: item.mia_auc[name]),
            }
            reversals.append(row)
    tables["forgetting_reversal"].extend(reversals)

    first_row, last_row = step_rows[0], step_rows[-1]
    transitions = len(order) - 1
    erosion = (
        first_row["retained_macro_f1"] - last_row["retained_macro_f1"]
    ) / transitions
    gold_erosion = (
        first_row["retrained_retained_macro_f1"] - last_row["retrained_retained_macro_f1"]
    ) / transitions
    final = [row for row in reversals if row["checked_at_step"] == len(order)]
    complete = last_row["status"] == "ok"

    def final_mean(key: str) -> float:
        return float(np.mean([row[key] for row in final])) if complete else math.nan

    tables["trajectory_summary"].append({
        **base,
        "steps": len(order),
        "status": last_row["status"],
        "knowledge_erosion_f1": erosion,
        "retrained_knowledge_erosion_f1": gold_erosion,
        "excess_knowledge_erosion_f1": erosion - gold_erosion,
        "mean_f1_reversal": final_mean("f1_reversal"),
        "mean_mia_auc_reversal": final_mean("mia_auc_reversal"),
        "first_abs_retained_f1_gap": abs(first_row["retained_f1_gap"]),
        "final_abs_retained_f1_gap": abs(last_row["retained_f1_gap"]),
        "abs_retained_f1_gap_growth": abs(last_row["retained_f1_gap"])
        - abs(first_row["retained_f1_gap"]),
        "final_worst_abs_mia_auc_gap": last_row["worst_abs_mia_auc_gap"],
        "total_seconds": last_row["cumulative_seconds"],
        "total_retraining_seconds": last_row["cumulative_retraining_seconds"],
        "retrain_once_at_end_seconds": last_row["retraining_seconds"],
        "first_step_costlier_than_retraining": _first_step([
            row["cumulative_seconds"] > row["cumulative_retraining_seconds"]
            for row in step_rows
        ]),
        f"first_step_failing_{AUDIT_REGIME}_audit": _first_step([
            row["status"] != "ok" or row[f"audit_overall_{AUDIT_REGIME}"] == "fail"
            for row in step_rows
        ]),
    })


def _joint_rows(
    base: Mapping[str, object],
    unit: _Unit,
    order: Sequence[str],
    label: str,
    steps: Sequence[_Step],
    joints: Mapping[frozenset[str], _Step],
    tables: dict[str, list[dict[str, object]]],
) -> None:
    for size in range(2, len(order) + 1):
        deleted = list(order[:size])
        reference = unit.reference(deleted)
        joint = joints[frozenset(deleted)]
        one_by_one = _gaps(steps[size - 1], reference, unit.names, deleted)
        at_once = _gaps(joint, reference, unit.names, deleted)
        row: dict[str, object] = {
            **base, "order": " > ".join(order), "method": label, "step": size,
            "deleted_domains": "+".join(sorted(deleted)),
            "sequential_status": one_by_one["status"], "joint_status": at_once["status"],
        }
        for key in ("retained_f1_gap", "deleted_f1_gap", "worst_abs_mia_auc_gap",
                    "retained_js_divergence", "deleted_js_divergence"):
            column = f"abs_{key}" if key.endswith("_f1_gap") else key
            row[f"sequential_{column}"] = abs(one_by_one[key])
            row[f"joint_{column}"] = abs(at_once[key])
            row[f"penalty_{column}"] = abs(one_by_one[key]) - abs(at_once[key])
        row["sequential_seconds"] = float(
            sum(item.online_seconds + item.refresh_seconds for item in steps[:size])
        )
        row["joint_seconds"] = joint.online_seconds + joint.refresh_seconds
        tables["sequential_vs_joint"].append(row)


def _run_unit(
    unit: _Unit, plan: Mapping[str, object], methods: Sequence[Method]
) -> dict[str, Rows]:
    base = {"architecture": unit.architecture, "seed": unit.seed}
    orders: list[list[str]] = plan["orders"]
    tables: dict[str, list[dict[str, object]]] = {name: [] for name in UNIT_TABLES}
    for order in orders:
        for size in range(1, len(order) + 1):
            unit.reference(order[:size])
    untouched = _Step(unit.original, unit.original_evaluation, 0.0, 0.0)
    for order in orders:
        retrained = [
            _Step(None, unit.reference(order[:k]).evaluation,
                  unit.reference(order[:k]).seconds, 0.0)
            for k in range(1, len(order) + 1)
        ]
        _sequence_rows(base, unit, order, ORIGINAL, [untouched] * len(order), tables)
        _sequence_rows(base, unit, order, RETRAINED, retrained, tables)
    joint_sets = {
        frozenset(order[:size]) for order in orders for size in range(2, len(order) + 1)
    }
    for method in methods:
        label = method[0]
        log_step(9, f"[sequence] {unit.architecture} seed={unit.seed} method={label}")
        joints = {key: unit.joint(method, list(key)) for key in joint_sets}
        for order in orders:
            steps = unit.sequence(method, order)
            _sequence_rows(base, unit, order, label, steps, tables)
            _joint_rows(base, unit, order, label, steps, joints, tables)

    models = len(methods) + 2
    depth = int(plan["depth"])
    expected = {
        "step_metrics": models * len(orders) * depth,
        "trajectory_summary": models * len(orders),
        "sequential_vs_joint": len(methods) * len(orders) * (depth - 1),
    }
    for name, count in expected.items():
        if len(tables[name]) != count:
            raise RuntimeError(f"{name}: {len(tables[name])} rows; expected {count}")
    return tables


def run_sequential(
    run_dir: str | Path | FinishedRun,
    *,
    depth: int | None = None,
    methods: Sequence[str] | None = None,
    sweeps: bool = False,
    device: str | None = None,
) -> Path:
    """Run the sequential-deletion stage on a completed run directory.

    Finished (architecture, seed) units are skipped on restart, so an
    interrupted stage resumes when called again with the same options.
    """

    run = FinishedRun.open(run_dir, device)
    plan = make_plan(run.config, depth, methods, sweeps)
    chosen = select_methods(run.config, plan["methods"], sweeps)
    environment = json.loads((run.path / "environment.json").read_text("utf-8"))
    # Retraining times are compared with method times measured now, so saved
    # references are reused only if they were timed on the same setup.
    reuse = all(environment.get(key) == value for key, value in run.hardware.items())
    print(describe_plan(plan))

    def work(architecture: str, seed: int):
        return lambda folder: _run_unit(
            _Unit(run, architecture, seed, folder, reuse), plan, chosen
        )

    def summarize(tables):
        return {
            "step_metrics_aggregated": aggregate_across_seeds(
                tables["step_metrics"], ["architecture", "method", "step"]
            ),
            "trajectory_summary_aggregated": aggregate_across_seeds(
                tables["trajectory_summary"], ["architecture", "method"]
            ),
        }

    return run_stage(
        run,
        "sequential",
        {**plan, "reused_single_deletion_references": reuse},
        {
            f"{architecture}/seed_{seed}": work(architecture, seed)
            for architecture, seed in run.models
        },
        summarize,
    )
