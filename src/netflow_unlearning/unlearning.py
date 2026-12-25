"""Published and NetFlow-specific approximate domain-unlearning methods."""

from __future__ import annotations

import itertools
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import TrainingConfig, UnlearningConfig
from .data import DomainSplit
from .models import state_nbytes
from .training import (
    DomainDeltas,
    TensorState,
    _stable_seed,
    _stratified_fraction_indices,
    cpu_state_dict,
    fixed_class_weights,
    iter_domain_batches,
    load_state_dict,
    make_optimizer,
    seed_everything,
    synchronize,
)


FisherState = dict[str, torch.Tensor]


@dataclass
class FisherEstimate:
    """A diagonal Fisher estimate plus transparent data-use accounting."""

    values: FisherState
    elapsed_seconds: float
    batches: int
    samples: int

    @property
    def storage_bytes(self) -> int:
        return state_nbytes(self.values)


@dataclass
class MethodResult:
    """Common return type used by every approximate unlearning method."""

    method: str
    state_dict: TensorState
    elapsed_seconds: float
    optimization_seconds: float
    optimizer_steps: int
    gradient_sample_exposures: int
    unique_forget_samples: int
    unique_retain_samples: int
    selection_inference_samples: int = 0
    temporary_storage_bytes: int = 0
    history: list[dict[str, float]] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)


def _parameter_change_diagnostics(
    original: Mapping[str, torch.Tensor],
    changed: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    squared = 0.0
    maximum = 0.0
    for name, old_value in original.items():
        difference = changed[name].detach().cpu().float() - old_value.detach().cpu().float()
        squared += float(torch.sum(difference * difference).item())
        if difference.numel():
            maximum = max(maximum, float(difference.abs().max().item()))
    return {
        "parameter_change_l2": float(math.sqrt(squared)),
        "parameter_change_max_abs": maximum,
    }


def rollback_state(
    original_state: Mapping[str, torch.Tensor],
    forget_delta: Mapping[str, torch.Tensor],
    scale: float = 1.0,
) -> TensorState:
    """Subtract cumulative SGD updates attributed to one domain."""

    rolled: TensorState = {}
    for name, value in original_state.items():
        result = value.detach().cpu().clone()
        if name in forget_delta:
            delta = forget_delta[name].detach().cpu().to(result.dtype)
            if delta.shape != result.shape:
                raise ValueError(
                    f"Delta shape mismatch for {name}: {delta.shape} vs {result.shape}"
                )
            result.sub_(delta, alpha=scale)
        rolled[name] = result
    extra = set(forget_delta) - set(original_state)
    if extra:
        raise ValueError(f"Forget delta contains unknown parameters: {sorted(extra)}")
    return rolled


def run_rollback_repair(
    model: nn.Module,
    original_state: Mapping[str, torch.Tensor],
    domain_deltas: DomainDeltas,
    forget_domain: str,
    domains: Mapping[str, DomainSplit],
    training_config: TrainingConfig,
    config: UnlearningConfig,
    device: torch.device,
    seed: int,
    repair_deltas: DomainDeltas | None = None,
) -> MethodResult:
    """Run the earlier amnesiac rollback as a documented negative baseline.

    Pass an empty ``repair_deltas`` to log each repair update by domain. Without
    it a later deletion could not undo what this repair learned from its domain.
    """

    if forget_domain not in domain_deltas:
        raise KeyError(f"No logged updates for forgotten domain {forget_domain!r}")
    retained = [name for name in domains if name != forget_domain]
    seed_everything(seed)
    synchronize(device)
    started = time.perf_counter()
    rolled = rollback_state(
        original_state,
        domain_deltas[forget_domain],
        scale=config.rollback_scale,
    )
    load_state_dict(model, rolled)
    model.to(device)

    optimizer_steps = 0
    samples_seen = 0
    optimization_seconds = 0.0
    if config.repair_epochs > 0:
        optimizer = make_optimizer(
            model.parameters(),
            training_config,
            learning_rate=config.repair_learning_rate,
        )
        criterion = nn.CrossEntropyLoss(
            weight=fixed_class_weights(training_config, device)
        )
        optimization_started = time.perf_counter()
        for epoch in range(1, config.repair_epochs + 1):
            model.train()
            for batch_domain, x_np, y_np, batch_seed in iter_domain_batches(
                domains,
                retained,
                batch_size=training_config.batch_size,
                seed=seed + epoch * 1_000_033,
                sampling=training_config.domain_sampling,
                fraction=config.repair_fraction,
            ):
                torch.manual_seed(batch_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(batch_seed)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).long().to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                if training_config.gradient_clip_norm > 0:
                    nn.utils.clip_grad_norm_(
                        model.parameters(), training_config.gradient_clip_norm
                    )
                before = (
                    {name: p.detach().clone() for name, p in model.named_parameters()}
                    if repair_deltas is not None
                    else {}
                )
                optimizer.step()
                if repair_deltas is not None:
                    with torch.no_grad():
                        logged = repair_deltas.setdefault(batch_domain, {})
                        for name, parameter in model.named_parameters():
                            update = parameter.detach() - before[name]
                            logged[name] = (
                                logged[name].add_(update) if name in logged else update
                            )
                optimizer_steps += 1
                samples_seen += len(y)
        synchronize(device)
        optimization_seconds = time.perf_counter() - optimization_started

    synchronize(device)
    elapsed = time.perf_counter() - started
    state = cpu_state_dict(model)
    repair_indices: dict[str, set[int]] = {name: set() for name in retained}
    for epoch in range(1, config.repair_epochs + 1):
        epoch_seed = seed + epoch * 1_000_033
        for name in retained:
            rng = np.random.default_rng(
                _stable_seed(epoch_seed, "rows", name, config.repair_fraction)
            )
            selected = _stratified_fraction_indices(
                domains[name].y_train, config.repair_fraction, rng
            )
            repair_indices[name].update(int(index) for index in selected)
    unique_retain = sum(len(indices) for indices in repair_indices.values())
    diagnostics: dict[str, object] = {
        "protocol": "amnesiac update subtraction plus custom retained repair",
        "rollback_scale": config.rollback_scale,
        "repair_epochs": config.repair_epochs,
        "repair_fraction": config.repair_fraction,
        **_parameter_change_diagnostics(original_state, state),
    }
    return MethodResult(
        method="rollback_repair",
        state_dict=state,
        elapsed_seconds=elapsed,
        optimization_seconds=optimization_seconds,
        optimizer_steps=optimizer_steps,
        gradient_sample_exposures=samples_seen,
        unique_forget_samples=0,
        unique_retain_samples=unique_retain if config.repair_epochs else 0,
        # A deployment must retain every domain's trace to be able to forget
        # any of them, so the whole trace is the honest storage figure.
        temporary_storage_bytes=sum(
            state_nbytes(state) for state in domain_deltas.values()
        ),
        diagnostics=diagnostics,
    )


def run_retain_finetune(
    model: nn.Module,
    original_state: Mapping[str, torch.Tensor],
    forget_domain: str,
    domains: Mapping[str, DomainSplit],
    training_config: TrainingConfig,
    config: UnlearningConfig,
    device: torch.device,
    seed: int,
    *,
    time_budget_seconds: float | None = None,
    max_steps: int | None = None,
    method_label: str = "retain_finetune",
) -> MethodResult:
    """Continue supervised training on the retain set only; never touches D_f.

    This is the simplest possible alternative to every other method here: no
    forget-side loss term, no logged updates, no Fisher estimate. It exists
    because the other methods' sophistication is only interesting if it beats
    this baseline, not merely retraining from scratch.

    With ``time_budget_seconds`` it trains for that long instead of for the
    configured epochs. The number of steps then depends on the machine, so it
    is recorded; passing it as ``max_steps`` repeats the run exactly.
    """

    retained = [name for name in domains if name != forget_domain]
    if not retained:
        raise ValueError("Retain-only fine-tuning needs at least one retained domain")
    seed_everything(seed)
    load_state_dict(model, original_state)
    model.to(device)

    optimizer = make_optimizer(
        model.parameters(),
        training_config,
        learning_rate=config.retain_finetune_learning_rate,
    )
    criterion = nn.CrossEntropyLoss(
        weight=fixed_class_weights(training_config, device)
    )

    optimizer_steps = 0
    samples_seen = 0
    epochs_started = 0
    limited = time_budget_seconds is not None or max_steps is not None
    synchronize(device)
    started = time.perf_counter()

    def used_up() -> bool:
        if max_steps is not None and optimizer_steps >= max_steps:
            return True
        return (
            time_budget_seconds is not None
            and time.perf_counter() - started >= time_budget_seconds
        )

    for epoch in (
        itertools.count(1) if limited else range(1, config.retain_finetune_epochs + 1)
    ):
        if limited and used_up():
            break
        epochs_started = epoch
        model.train()
        for _, x_np, y_np, batch_seed in iter_domain_batches(
            domains,
            retained,
            batch_size=training_config.batch_size,
            seed=seed + epoch * 1_000_153,
            sampling=training_config.domain_sampling,
            fraction=config.retain_finetune_fraction,
        ):
            torch.manual_seed(batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(batch_seed)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            if training_config.gradient_clip_norm > 0:
                nn.utils.clip_grad_norm_(
                    model.parameters(), training_config.gradient_clip_norm
                )
            optimizer.step()
            optimizer_steps += 1
            samples_seen += len(y)
            if limited and used_up():
                break
    synchronize(device)
    elapsed = time.perf_counter() - started
    state = cpu_state_dict(model)

    if config.retain_finetune_fraction >= 1.0:  # each epoch visits every row
        unique_retain = sum(len(domains[name].y_train) for name in retained)
    else:
        finetune_indices: dict[str, set[int]] = {name: set() for name in retained}
        for epoch in range(1, epochs_started + 1):
            epoch_seed = seed + epoch * 1_000_153
            for name in retained:
                rng = np.random.default_rng(
                    _stable_seed(epoch_seed, "rows", name, config.retain_finetune_fraction)
                )
                selected = _stratified_fraction_indices(
                    domains[name].y_train, config.retain_finetune_fraction, rng
                )
                finetune_indices[name].update(int(index) for index in selected)
        unique_retain = sum(len(indices) for indices in finetune_indices.values())
    unique_retain = min(unique_retain, samples_seen)

    diagnostics: dict[str, object] = {
        "protocol": "retain-only supervised fine-tuning (no forget access, no caches)",
        "repair_epochs": config.retain_finetune_epochs,
        "repair_fraction": config.retain_finetune_fraction,
        "learning_rate": config.retain_finetune_learning_rate,
        **_parameter_change_diagnostics(original_state, state),
    }
    if limited:
        rows = sum(len(domains[name].y_train) for name in retained)
        diagnostics.update({
            "protocol": "retain-only fine-tuning for as long as SCRUB+R took",
            "repair_epochs": samples_seen / (rows * config.retain_finetune_fraction),
            "time_budget_seconds": time_budget_seconds,
        })
    return MethodResult(
        method=method_label,
        state_dict=state,
        elapsed_seconds=elapsed,
        optimization_seconds=elapsed,
        optimizer_steps=optimizer_steps,
        gradient_sample_exposures=samples_seen,
        unique_forget_samples=0,
        unique_retain_samples=unique_retain,
        temporary_storage_bytes=0,
        diagnostics=diagnostics,
    )


def compute_diagonal_fisher(
    model: nn.Module,
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    batch_size: int,
    device: torch.device,
    class_label: int | None = None,
) -> FisherEstimate:
    """Use the public SSD batch-gradient-squared importance estimator.

    The estimator uses unweighted cross-entropy, squares the gradient of each
    batch-mean loss, and averages those squared gradients across batches.  Every
    selected training row is visited exactly once; validation and test rows are
    never used. Evaluation mode disables dropout during importance estimation.
    Domain-aligned batches are identical in the full and forgotten estimates.
    This is an importance proxy, NOT the mean of per-example squared gradients;
    changing batch size or composition changes the estimator.
    """

    if class_label not in {None, 0, 1}:
        raise ValueError("class_label must be None, 0, or 1")
    selected = list(domain_names)
    if not selected:
        raise ValueError("Fisher estimation requires at least one domain")

    model.to(device)
    previous_mode = model.training
    model.eval()
    importance = {
        name: torch.zeros_like(parameter, device=device)
        for name, parameter in model.named_parameters()
    }
    criterion = nn.CrossEntropyLoss()
    batches = 0
    samples = 0
    synchronize(device)
    started = time.perf_counter()

    for domain_name in selected:
        split = domains[domain_name]
        if class_label is None:
            indices = np.arange(len(split.y_train), dtype=np.int64)
        else:
            indices = np.flatnonzero(split.y_train == class_label).astype(
                np.int64, copy=False
            )
            if not len(indices):
                raise ValueError(
                    f"{domain_name!r} has no class-{class_label} training rows; "
                    "class-balanced DC-SSD cannot be computed faithfully"
                )

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            x = torch.from_numpy(split.x_train[batch_indices]).to(device)
            y = torch.from_numpy(split.y_train[batch_indices]).long().to(device)
            model.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        importance[name].add_(parameter.grad.detach().square())
            batches += 1
            samples += len(y)

    if batches == 0:
        raise RuntimeError("Fisher estimation produced no batches")
    with torch.no_grad():
        for tensor in importance.values():
            tensor.div_(float(batches))
            if not torch.isfinite(tensor).all() or bool((tensor < 0).any()):
                raise FloatingPointError("Fisher importance must be finite and nonnegative")
    synchronize(device)
    elapsed = time.perf_counter() - started
    model.zero_grad(set_to_none=True)
    if previous_mode:
        model.train()
    values = {name: tensor.detach().cpu().clone() for name, tensor in importance.items()}
    return FisherEstimate(values, elapsed, batches, samples)


def compute_domain_class_fisher_bank(
    model: nn.Module,
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    batch_size: int,
    device: torch.device,
    *,
    class_balanced: bool = True,
) -> tuple[dict[str, FisherEstimate], dict[str, object]]:
    """Cache a balanced or empirical-weighted class-conditional Fisher bank.

    Both variants use the same per-class rows, batches, squared-gradient
    estimator, and original model. Only the final class mixture weights
    change, isolating class weighting from within-batch cancellation.
    Every training row is visited once in either separately timed bank.
    """

    bank: dict[str, FisherEstimate] = {}
    class_sample_counts: dict[str, dict[str, int]] = {}
    class_mixture_weights: dict[str, dict[str, float]] = {}
    started = time.perf_counter()
    for domain_name in domain_names:
        by_class: dict[int, FisherEstimate] = {}
        for label in (0, 1):
            by_class[label] = compute_diagonal_fisher(
                model,
                domains,
                [domain_name],
                batch_size,
                device,
                class_label=label,
            )
        total_samples = by_class[0].samples + by_class[1].samples
        weights = (
            (0.5, 0.5)
            if class_balanced
            else (
                by_class[0].samples / total_samples,
                by_class[1].samples / total_samples,
            )
        )
        combined_values = {
            name: weights[0] * by_class[0].values[name].float()
            + weights[1] * by_class[1].values[name].float()
            for name in by_class[0].values
        }
        bank[domain_name] = FisherEstimate(
            values=combined_values,
            elapsed_seconds=(
                by_class[0].elapsed_seconds + by_class[1].elapsed_seconds
            ),
            batches=by_class[0].batches + by_class[1].batches,
            samples=by_class[0].samples + by_class[1].samples,
        )
        class_sample_counts[domain_name] = {
            "benign": by_class[0].samples,
            "attack": by_class[1].samples,
        }
        class_mixture_weights[domain_name] = {
            "benign": weights[0],
            "attack": weights[1],
        }
    elapsed = time.perf_counter() - started
    storage = sum(
        estimate.storage_bytes for estimate in bank.values()
    )
    samples = sum(
        estimate.samples for estimate in bank.values()
    )
    batches = sum(
        estimate.batches for estimate in bank.values()
    )
    details = {
        "elapsed_seconds": elapsed,
        "storage_bytes": storage,
        "samples_seen": samples,
        "batches": batches,
        "domains": len(bank),
        "classes_per_domain": 2,
        "class_sample_counts": class_sample_counts,
        "class_mixture_weights": class_mixture_weights,
        "class_weighting": "equal 0.5/0.5" if class_balanced else "empirical training fractions",
        "estimator": "class-conditional mean squared batch-mean CE gradient",
    }
    return bank, details


def compute_domain_fisher_bank(
    model: nn.Module,
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, FisherEstimate], dict[str, object]]:
    """Cache empirical-weighted class-conditional tensors for the ablation."""

    return compute_domain_class_fisher_bank(
        model, domains, domain_names, batch_size, device, class_balanced=False
    )


def _mean_fisher(states: Sequence[Mapping[str, torch.Tensor]]) -> FisherState:
    if not states:
        raise ValueError("Cannot average an empty Fisher collection")
    names = list(states[0])
    if any(list(state) != names for state in states[1:]):
        raise ValueError("Fisher parameter names or order differ")
    return {
        name: torch.stack([state[name].float() for state in states], dim=0).mean(0)
        for name in names
    }


def _max_fisher(states: Sequence[Mapping[str, torch.Tensor]]) -> FisherState:
    if not states:
        raise ValueError("Cannot maximize an empty Fisher collection")
    names = list(states[0])
    if any(list(state) != names for state in states[1:]):
        raise ValueError("Fisher parameter names or order differ")
    return {
        name: torch.stack([state[name].float() for state in states], dim=0).amax(0)
        for name in names
    }


def _balanced_domain_fisher(
    by_class: Mapping[int, FisherEstimate],
) -> FisherState:
    if set(by_class) != {0, 1}:
        raise ValueError("DC-SSD requires Fisher estimates for both binary classes")
    return _mean_fisher([by_class[0].values, by_class[1].values])


def _apply_ssd_rule(
    model: nn.Module,
    reference_importance: Mapping[str, torch.Tensor],
    forget_importance: Mapping[str, torch.Tensor],
    alpha: float,
    dampening_lambda: float,
    epsilon: float,
) -> dict[str, object]:
    """Apply SSD selection and dampening without ever amplifying a weight."""

    selected_total = 0
    changed_total = 0
    parameter_total = 0
    selected_by_parameter: dict[str, int] = {}
    parameter_size_by_parameter: dict[str, int] = {}
    ratios_for_summary: list[torch.Tensor] = []
    factors_for_summary: list[torch.Tensor] = []
    reference_parts: list[torch.Tensor] = []
    forget_parts: list[torch.Tensor] = []

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in reference_importance or name not in forget_importance:
                raise KeyError(f"Missing Fisher tensor for parameter {name!r}")
            reference = reference_importance[name].to(parameter.device).float()
            forget = forget_importance[name].to(parameter.device).float()
            if reference.shape != parameter.shape or forget.shape != parameter.shape:
                raise ValueError(f"Fisher shape mismatch for {name}")
            selected = forget > alpha * reference
            # Match the published SSD update exactly on selected coordinates.
            # Selection guarantees ``forget > 0``, so no stabilizing epsilon is
            # needed in the actual dampening ratio.  Unselected coordinates stay 1.
            # Indexing with the mask instead reads and writes wrong positions on
            # some Mac GPUs (seen with torch 2.2.2), so torch.where is used.
            factor = torch.where(
                selected,
                torch.clamp(dampening_lambda * reference / forget, min=0.0, max=1.0),
                torch.ones_like(forget),
            )
            before = parameter.detach().clone()
            parameter.copy_(
                torch.where(selected, before * factor.to(parameter.dtype), before)
            )
            changed = selected & (parameter != before)
            count = int(selected.sum().item())
            selected_by_parameter[name] = count
            parameter_size_by_parameter[name] = parameter.numel()
            selected_total += count
            changed_total += int(changed.sum().item())
            parameter_total += parameter.numel()
            finite_ratio = torch.where(
                reference > 0,
                forget / reference.clamp_min(torch.finfo(reference.dtype).tiny),
                torch.where(forget > 0, torch.full_like(forget, float("inf")), torch.zeros_like(forget)),
            )
            ratios_for_summary.append(finite_ratio.detach().cpu().reshape(-1))
            reference_parts.append(reference.detach().cpu().reshape(-1))
            forget_parts.append(forget.detach().cpu().reshape(-1))
            if count:
                factors_for_summary.append(factor.cpu()[selected.cpu()])

    ratios = torch.cat(ratios_for_summary)
    finite_ratios = ratios[torch.isfinite(ratios)]
    selected_factors = (
        torch.cat(factors_for_summary) if factors_for_summary else torch.empty(0)
    )
    reference_vector = torch.cat(reference_parts).double()
    forget_vector = torch.cat(forget_parts).double()
    fisher_cosine = float(
        torch.dot(reference_vector, forget_vector).item()
        / max(
            float(torch.linalg.vector_norm(reference_vector).item())
            * float(torch.linalg.vector_norm(forget_vector).item()),
            epsilon,
        )
    )
    if selected_total == 0:
        warnings.warn(
            f"SSD selected zero parameters at alpha={alpha}. The returned model "
            "is intentionally left unchanged; this is a result, not a hidden fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "alpha": alpha,
        "lambda": dampening_lambda,
        "selected_parameter_count": selected_total,
        "selected_parameter_fraction": selected_total / max(parameter_total, 1),
        "effectively_changed_parameter_count": changed_total,
        "selection_status": (
            "no_parameters_selected" if selected_total == 0
            else "selected_but_no_weights_changed" if changed_total == 0
            else "weights_changed"
        ),
        "total_parameter_count": parameter_total,
        "selected_by_parameter": selected_by_parameter,
        "parameter_size_by_parameter": parameter_size_by_parameter,
        "reference_forget_fisher_cosine_similarity": fisher_cosine,
        "finite_ratio_max": (
            float(finite_ratios.max().item()) if finite_ratios.numel() else math.nan
        ),
        "finite_ratio_median": (
            float(finite_ratios.median().item()) if finite_ratios.numel() else math.nan
        ),
        "dampening_factor_min": (
            float(selected_factors.min().item()) if selected_factors.numel() else 1.0
        ),
        "dampening_factor_median": (
            float(selected_factors.median().item()) if selected_factors.numel() else 1.0
        ),
        "dampening_factor_max": (
            float(selected_factors.max().item()) if selected_factors.numel() else 1.0
        ),
    }


def ssd_threshold_preflight(
    domains: Mapping[str, DomainSplit], config: UnlearningConfig
) -> list[dict[str, object]]:
    """Flag unreachable thresholds for this domain-aligned batch estimator.

    Since F_D is an average of nonnegative squared batch gradients and contains
    the exact forgotten batches, F_f <= (B_D / B_f) F_D coordinatewise.
    This is a batch-count bound, not a sample-count bound. It does not imply
    that a threshold below the bound selects any parameters or forgets well.
    """

    if "ssd_canonical" not in config.methods:
        return []
    batch_counts = {
        name: math.ceil(len(split.y_train) / config.fisher_batch_size)
        for name, split in domains.items()
    }
    if any(count == 0 for count in batch_counts.values()):
        raise ValueError("SSD requires nonempty training partitions")
    total_batches = sum(batch_counts.values())
    rows = []
    for label, method, overrides in config.expanded_methods():
        if method != "ssd_canonical":
            continue
        alpha = float(overrides.get("alpha", config.ssd_alpha))
        for name, count in batch_counts.items():
            bound = total_batches / count
            rows.append({
                "method": label,
                "forgotten_domain": name,
                "alpha": alpha,
                "full_fisher_batches": total_batches,
                "forget_fisher_batches": count,
                "batch_normalized_ratio_upper_bound": bound,
                "structural_noop": alpha >= bound,
            })
    return rows


def run_canonical_ssd(
    model: nn.Module,
    original_state: Mapping[str, torch.Tensor],
    full_fisher: FisherEstimate,
    forget_domain: str,
    domains: Mapping[str, DomainSplit],
    config: UnlearningConfig,
    device: torch.device,
    alpha: float | None = None,
    method_label: str = "ssd_canonical",
) -> MethodResult:
    """Run canonical AAAI SSD using full D and full D_f train partitions.

    ``alpha`` overrides ``config.ssd_alpha`` for sweep variants; the published
    selection/dampening equation itself is unchanged.
    """

    alpha_used = config.ssd_alpha if alpha is None else float(alpha)

    load_state_dict(model, original_state)
    model.to(device)
    synchronize(device)
    started = time.perf_counter()
    forget_fisher = compute_diagonal_fisher(
        model,
        domains,
        [forget_domain],
        config.fisher_batch_size,
        device,
    )
    expected_batches = sum(
        math.ceil(len(split.y_train) / config.fisher_batch_size)
        for split in domains.values()
    )
    if full_fisher.batches != expected_batches:
        raise ValueError("Full Fisher cache does not match this domain/batch configuration")
    batch_ratio_bound = full_fisher.batches / forget_fisher.batches
    diagnostics = _apply_ssd_rule(
        model,
        full_fisher.values,
        forget_fisher.values,
        alpha_used,
        config.ssd_lambda,
        config.fisher_epsilon,
    )
    synchronize(device)
    elapsed = time.perf_counter() - started
    state = cpu_state_dict(model)
    forget_fraction = len(domains[forget_domain].y_train) / max(
        sum(len(split.y_train) for split in domains.values()), 1
    )
    diagnostics.update(
        {
            "protocol": "canonical SSD (Foster et al., AAAI 2024)",
            "alpha_is_configured_default": alpha_used == config.ssd_alpha,
            "alpha_matches_published_cifar_resnet_setting": alpha_used == 10.0,
            "fisher_scope": "100% pooled train cache plus 100% forgotten train online",
            "forget_training_fraction": forget_fraction,
            "batch_normalized_ratio_upper_bound": batch_ratio_bound,
            "full_fisher_batches": full_fisher.batches,
            "structural_noop": alpha_used >= batch_ratio_bound,
            "forget_fisher_batches": forget_fisher.batches,
            "forget_fisher_samples": forget_fisher.samples,
            **_parameter_change_diagnostics(original_state, state),
        }
    )
    return MethodResult(
        method=method_label,
        state_dict=state,
        elapsed_seconds=elapsed,
        optimization_seconds=0.0,
        optimizer_steps=0,
        gradient_sample_exposures=forget_fisher.samples,
        unique_forget_samples=forget_fisher.samples,
        unique_retain_samples=0,
        temporary_storage_bytes=forget_fisher.storage_bytes,
        diagnostics=diagnostics,
    )


def run_dc_ssd(
    model: nn.Module,
    original_state: Mapping[str, torch.Tensor],
    fisher_bank: Mapping[str, FisherEstimate],
    forget_domain: str,
    config: UnlearningConfig,
    device: torch.device,
    *,
    method_label: str = "dc_ssd",
    class_balanced: bool = True,
    contrastive: bool = True,
) -> MethodResult:
    """Run DC-SSD or a single-component ablation using a prepared Fisher bank."""

    retained = [name for name in fisher_bank if name != forget_domain]
    if not retained:
        raise ValueError("DC-SSD needs at least one retained domain")
    reference_domains = retained if contrastive else list(fisher_bank)
    no_contrast_bound = (
        float(len(reference_domains)) if config.dc_ssd_reference == "mean" else 1.0
    )
    load_state_dict(model, original_state)
    model.to(device)
    synchronize(device)
    started = time.perf_counter()
    forget_importance = fisher_bank[forget_domain].values
    reference_importances = [fisher_bank[name].values for name in reference_domains]
    if config.dc_ssd_reference == "mean":
        reference = _mean_fisher(reference_importances)
    else:
        reference = _max_fisher(reference_importances)
    diagnostics = _apply_ssd_rule(
        model,
        reference,
        forget_importance,
        config.dc_ssd_alpha,
        config.dc_ssd_lambda,
        config.fisher_epsilon,
    )
    synchronize(device)
    elapsed = time.perf_counter() - started
    state = cpu_state_dict(model)
    bank_storage = sum(estimate.storage_bytes for estimate in fisher_bank.values())
    if class_balanced and contrastive:
        protocol = "proposed class-balanced domain-contrastive SSD"
    elif class_balanced:
        protocol = "DC-SSD ablation: class-balanced Fisher without retained-only contrast"
    elif contrastive:
        protocol = "DC-SSD ablation: retained-domain contrast without class balancing"
    else:
        raise ValueError("At least one DC-SSD component must be enabled")
    diagnostics.update(
        {
            "protocol": protocol,
            "ablation_class_balanced": class_balanced,
            "ablation_contrastive": contrastive,
            "no_contrast_ratio_upper_bound": no_contrast_bound if not contrastive else None,
            "structural_noop": bool(
                not contrastive and config.dc_ssd_alpha >= no_contrast_bound
            ),
            "class_weighting": "equal 0.5/0.5" if class_balanced else "empirical training fractions within domain",
            "fisher_estimator": "class-conditional mean squared batch-mean CE gradient",
            "domain_weighting": "equal across reference domains",
            "reference_domain_scope": "retained only" if contrastive else "all domains including forgotten",
            "retained_reference": config.dc_ssd_reference,
            "online_raw_retain_rows": 0,
            "online_raw_forget_rows": 0,
            "cache_policy_note": (
                "The shared bank is kept only to benchmark independent deletion "
                "scenarios; a deployment must purge the forgotten domain entry."
            ),
            **_parameter_change_diagnostics(original_state, state),
        }
    )
    return MethodResult(
        method=method_label,
        state_dict=state,
        elapsed_seconds=elapsed,
        optimization_seconds=0.0,
        optimizer_steps=0,
        gradient_sample_exposures=0,
        unique_forget_samples=0,
        unique_retain_samples=0,
        temporary_storage_bytes=bank_storage,
        diagnostics=diagnostics,
    )

def _scrub_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Teacher-to-student distillation divergence used by SCRUB."""

    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature**2)


@torch.inference_mode()
def _classification_error(
    model: nn.Module,
    values: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    model.to(device)
    incorrect = 0
    for start in range(0, len(labels), batch_size):
        x = torch.from_numpy(values[start : start + batch_size]).to(device)
        y = torch.from_numpy(labels[start : start + batch_size]).long().to(device)
        incorrect += int((model(x).argmax(1) != y).sum().item())
    return incorrect / max(len(labels), 1)


def _make_scrub_optimizer(
    parameters: object, config: UnlearningConfig, learning_rate: float | None = None
) -> torch.optim.Optimizer:
    lr = config.scrub_learning_rate if learning_rate is None else float(learning_rate)
    if config.scrub_optimizer == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=config.scrub_momentum,
            weight_decay=config.scrub_weight_decay,
        )
    return torch.optim.Adam(
        parameters,
        lr=lr,
        weight_decay=config.scrub_weight_decay,
    )


def run_scrub_r(
    student: nn.Module,
    teacher: nn.Module,
    original_state: Mapping[str, torch.Tensor],
    forget_domain: str,
    domains: Mapping[str, DomainSplit],
    training_config: TrainingConfig,
    config: UnlearningConfig,
    device: torch.device,
    seed: int,
    learning_rate: float | None = None,
    method_label: str = "scrub_r",
) -> MethodResult:
    """Run original SCRUB min/max optimization and its privacy rewind rule.

    ``learning_rate`` overrides ``config.scrub_learning_rate`` for sweep rows.
    """

    lr_used = config.scrub_learning_rate if learning_rate is None else float(learning_rate)

    retained = [name for name in domains if name != forget_domain]
    if not retained:
        raise ValueError("SCRUB needs at least one retained domain")
    seed_everything(seed)
    load_state_dict(student, original_state)
    load_state_dict(teacher, original_state)
    student.to(device)
    teacher.to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    optimizer = _make_scrub_optimizer(student.parameters(), config, lr_used)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config.scrub_lr_milestones,
        gamma=config.scrub_lr_decay_factor,
    )
    criterion = nn.CrossEntropyLoss()
    checkpoints: list[TensorState] = []
    history: list[dict[str, float]] = []
    optimizer_steps = 0
    gradient_exposures = 0
    selection_exposures = 0
    optimization_seconds = 0.0
    largest_preclip_grad_norm = 0.0

    synchronize(device)
    started = time.perf_counter()
    for outer_step in range(1, config.scrub_steps + 1):
        used_learning_rate = float(optimizer.param_groups[0]["lr"])
        max_kl_sum = 0.0
        max_samples = 0
        if outer_step <= config.scrub_max_steps:
            student.train()
            phase_started = time.perf_counter()
            for _, x_np, y_np, batch_seed in iter_domain_batches(
                domains,
                [forget_domain],
                batch_size=config.scrub_forget_batch_size,
                seed=seed + outer_step * 1_000_081,
                sampling="proportional",
                fraction=1.0,
            ):
                torch.manual_seed(batch_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(batch_seed)
                x = torch.from_numpy(x_np).to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    teacher_logits = teacher(x)
                student_logits = student(x)
                divergence = _scrub_kl(
                    student_logits, teacher_logits, config.scrub_temperature
                )
                if not torch.isfinite(divergence):
                    raise FloatingPointError(
                        f"Non-finite SCRUB forget divergence: method={method_label}, "
                        f"lr={lr_used:g}, outer_step={outer_step}. "
                        "The KL-ascent phase became numerically unstable."
                    )
                (-divergence).backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    student.parameters(),
                    config.scrub_gradient_clip_norm,
                    error_if_nonfinite=True,
                )
                largest_preclip_grad_norm = max(
                    largest_preclip_grad_norm, float(grad_norm.detach().cpu().item())
                )
                optimizer.step()
                optimizer_steps += 1
                gradient_exposures += len(x)
                max_kl_sum += float(divergence.detach().item()) * len(x)
                max_samples += len(x)
            synchronize(device)
            optimization_seconds += time.perf_counter() - phase_started

        student.train()
        min_kl_sum = 0.0
        min_ce_sum = 0.0
        min_samples = 0
        phase_started = time.perf_counter()
        for _, x_np, y_np, batch_seed in iter_domain_batches(
            domains,
            retained,
            batch_size=config.scrub_retain_batch_size,
            seed=seed + outer_step * 1_000_099,
            sampling="proportional",
            fraction=1.0,
        ):
            torch.manual_seed(batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(batch_seed)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher_logits = teacher(x)
            student_logits = student(x)
            divergence = _scrub_kl(
                student_logits, teacher_logits, config.scrub_temperature
            )
            classification = criterion(student_logits, y)
            objective = (
                config.scrub_alpha * divergence
                + config.scrub_gamma * classification
            )
            if not torch.isfinite(objective):
                raise FloatingPointError(
                    f"Non-finite SCRUB retain objective: method={method_label}, "
                    f"lr={lr_used:g}, outer_step={outer_step}."
                )
            objective.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                student.parameters(),
                config.scrub_gradient_clip_norm,
                error_if_nonfinite=True,
            )
            largest_preclip_grad_norm = max(
                largest_preclip_grad_norm, float(grad_norm.detach().cpu().item())
            )
            optimizer.step()
            optimizer_steps += 1
            gradient_exposures += len(y)
            min_kl_sum += float(divergence.detach().item()) * len(y)
            min_ce_sum += float(classification.detach().item()) * len(y)
            min_samples += len(y)
        synchronize(device)
        optimization_seconds += time.perf_counter() - phase_started
        scheduler.step()

        split = domains[forget_domain]
        forget_train_error = _classification_error(
            student,
            split.x_train,
            split.y_train,
            device,
            max(config.scrub_forget_batch_size, config.scrub_retain_batch_size) * 4,
        )
        selection_exposures += len(split.y_train)
        checkpoints.append(cpu_state_dict(student))
        history.append(
            {
                "step": float(outer_step),
                "learning_rate": used_learning_rate,
                "forget_max_kl": max_kl_sum / max(max_samples, 1),
                "retain_min_kl": min_kl_sum / max(min_samples, 1),
                "retain_cross_entropy": min_ce_sum / max(min_samples, 1),
                "forget_train_error": forget_train_error,
            }
        )

    split = domains[forget_domain]
    final_validation_error = _classification_error(
        student,
        split.x_val,
        split.y_val,
        device,
        max(config.scrub_forget_batch_size, config.scrub_retain_batch_size) * 4,
    )
    selection_exposures += len(split.y_val)
    chosen_index = int(
        np.argmin(
            [
                abs(row["forget_train_error"] - final_validation_error)
                for row in history
            ]
        )
    )
    chosen_step = chosen_index + 1
    load_state_dict(student, checkpoints[chosen_index])
    history[chosen_index]["selected_by_rewind"] = 1.0
    for index, row in enumerate(history):
        if index != chosen_index:
            row["selected_by_rewind"] = 0.0
        row["final_same_domain_validation_error"] = final_validation_error

    synchronize(device)
    elapsed = time.perf_counter() - started
    state = cpu_state_dict(student)
    for name, value in teacher.state_dict().items():
        if not torch.equal(value.detach().cpu(), original_state[name].detach().cpu()):
            raise RuntimeError(f"Frozen SCRUB teacher changed at {name}")
    if any(parameter.grad is not None for parameter in teacher.parameters()):
        raise RuntimeError("Frozen SCRUB teacher unexpectedly accumulated gradients")
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise FloatingPointError("SCRUB produced non-finite model state")
    checkpoint_bytes = state_nbytes(state)
    diagnostics: dict[str, object] = {
        "protocol": "SCRUB+R (Kurmanji et al., NeurIPS 2023)",
        "teacher_frozen": True,
        "forget_max_steps": config.scrub_max_steps,
        "total_min_steps": config.scrub_steps,
        "chosen_rewind_step": chosen_step,
        "final_same_domain_validation_error": final_validation_error,
        "chosen_forget_train_error": history[chosen_index]["forget_train_error"],
        "temperature": config.scrub_temperature,
        "alpha_retain_kl": config.scrub_alpha,
        "gamma_retain_ce": config.scrub_gamma,
        "optimizer": config.scrub_optimizer,
        "learning_rate": lr_used,
        "learning_rate_is_configured_default": lr_used == config.scrub_learning_rate,
        "learning_rate_matches_published_cifar_setting": lr_used == 5e-4,
        "lr_milestones": config.scrub_lr_milestones,
        "schedule_scope": "NetFlow short-run adaptation; not exact image-experiment reproduction",
        "weight_decay": config.scrub_weight_decay,
        "momentum": config.scrub_momentum if config.scrub_optimizer == "sgd" else 0.0,
        "forget_batch_size": config.scrub_forget_batch_size,
        "retain_batch_size": config.scrub_retain_batch_size,
        "gradient_clipping": True,
        "gradient_clip_norm": config.scrub_gradient_clip_norm,
        "largest_preclip_grad_norm": largest_preclip_grad_norm,
        "gradient_clipping_scope": (
            "NetFlow numerical-stability adaptation for large whole-domain deletion; "
            "SCRUB objective and max/min schedule are unchanged"
        ),
        "rewind_reference_uses": "forgotten-domain validation split, never test",
        **_parameter_change_diagnostics(original_state, state),
    }
    return MethodResult(
        method=method_label,
        state_dict=state,
        elapsed_seconds=elapsed,
        optimization_seconds=optimization_seconds,
        optimizer_steps=optimizer_steps,
        gradient_sample_exposures=gradient_exposures,
        unique_forget_samples=len(split.y_train),
        unique_retain_samples=sum(len(domains[name].y_train) for name in retained),
        selection_inference_samples=selection_exposures,
        temporary_storage_bytes=(len(checkpoints) + 1) * checkpoint_bytes,
        history=history,
        diagnostics=diagnostics,
    )


# Which cached Fisher information each dampening method needs.
FISHER_KINDS = {
    "ssd_canonical": "full",
    "dc_ssd": "balanced",
    "dc_ssd_no_contrast": "balanced",
    "dc_ssd_no_class_balance": "empirical",
}


def prepare_fisher(
    kind: str,
    model: nn.Module,
    domains: Mapping[str, DomainSplit],
    config: UnlearningConfig,
    device: torch.device,
) -> tuple[FisherEstimate | dict[str, FisherEstimate], float]:
    """Compute one kind of Fisher cache over ``domains``; also return its cost."""

    names = list(domains)
    if kind == "full":
        estimate = compute_diagonal_fisher(
            model, domains, names, config.fisher_batch_size, device
        )
        return estimate, estimate.elapsed_seconds
    bank, details = compute_domain_class_fisher_bank(
        model, domains, names, config.fisher_batch_size, device,
        class_balanced=(kind == "balanced"),
    )
    return bank, float(details["elapsed_seconds"])


def run_method(
    method: tuple[str, str, Mapping[str, float]],
    new_model: Callable[[], nn.Module],
    state: Mapping[str, torch.Tensor],
    forget_domain: str,
    domains: Mapping[str, DomainSplit],
    training_config: TrainingConfig,
    config: UnlearningConfig,
    device: torch.device,
    seed: int,
    fisher: FisherEstimate | dict[str, FisherEstimate] | None = None,
) -> MethodResult:
    """Run one ``expanded_methods`` entry that needs no logged training updates."""

    label, base, overrides = method
    if base == "retain_finetune":
        return run_retain_finetune(
            new_model(), state, forget_domain, domains, training_config, config,
            device, seed,
        )
    if base == "ssd_canonical":
        return run_canonical_ssd(
            new_model(), state, fisher, forget_domain, domains, config, device,
            alpha=overrides.get("alpha"), method_label=label,
        )
    if base in FISHER_KINDS:
        return run_dc_ssd(
            new_model(), state, fisher, forget_domain, config, device,
            method_label=label,
            class_balanced=(base != "dc_ssd_no_class_balance"),
            contrastive=(base != "dc_ssd_no_contrast"),
        )
    if base == "scrub_r":
        return run_scrub_r(
            new_model(), new_model(), state, forget_domain, domains, training_config,
            config, device, seed,
            learning_rate=overrides.get("learning_rate"), method_label=label,
        )
    raise ValueError(f"{label} cannot be run here")
