"""Deterministic multi-domain training with per-domain update accounting."""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import TrainingConfig
from .data import DomainSplit
from .models import state_nbytes


TensorState = dict[str, torch.Tensor]
DomainDeltas = dict[str, TensorState]


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:  # older torch
            torch.use_deterministic_algorithms(True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
    return device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def cpu_state_dict(model: nn.Module) -> TensorState:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def _cpu_deltas(deltas: DomainDeltas) -> DomainDeltas:
    return {
        domain: {name: tensor.detach().cpu().clone() for name, tensor in state.items()}
        for domain, state in deltas.items()
    }


def load_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    model.load_state_dict({name: tensor.clone() for name, tensor in state.items()})


def fixed_class_weights(config: TrainingConfig, device: torch.device) -> torch.Tensor:
    """Return predeclared loss weights that no dataset can influence."""

    return torch.tensor(config.fixed_class_weights, dtype=torch.float32, device=device)


def make_optimizer(
    parameters: Iterator[nn.Parameter] | Sequence[nn.Parameter],
    config: TrainingConfig,
    learning_rate: float | None = None,
) -> torch.optim.Optimizer:
    """Construct the configured optimizer and keep strict SGD explicit."""

    lr = config.learning_rate if learning_rate is None else learning_rate
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=config.sgd_momentum,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=config.weight_decay)
    raise ValueError(f"Unknown optimizer: {config.optimizer}")


def _stable_seed(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _stratified_fraction_indices(
    labels: np.ndarray, fraction: float, rng: np.random.Generator
) -> np.ndarray:
    if fraction >= 1.0:
        indices = np.arange(len(labels), dtype=np.int64)
        rng.shuffle(indices)
        return indices
    parts: list[np.ndarray] = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels == label)
        count = max(1, round(len(candidates) * fraction))
        parts.append(
            rng.choice(candidates, size=min(count, len(candidates)), replace=False)
        )
    indices = np.concatenate(parts).astype(np.int64, copy=False)
    rng.shuffle(indices)
    return indices


def iter_domain_batches(
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    batch_size: int,
    seed: int,
    sampling: str = "proportional",
    fraction: float = 1.0,
) -> Iterator[tuple[str, np.ndarray, np.ndarray, int]]:
    """Yield domain-homogeneous batches in a shuffled multi-domain schedule.

    Homogeneous batches are required for attributing each optimizer update to a
    domain.  ``proportional`` traverses every selected row once.  ``balanced``
    cycles smaller domains until each domain contributes the same batch count.
    """

    chunks: dict[str, list[np.ndarray]] = {}
    for name in domain_names:
        rng = np.random.default_rng(_stable_seed(seed, "rows", name, fraction))
        chosen = _stratified_fraction_indices(domains[name].y_train, fraction, rng)
        chunks[name] = [
            chosen[start : start + batch_size]
            for start in range(0, len(chosen), batch_size)
        ]

    schedule: list[tuple[str, int]] = []
    if sampling == "proportional":
        for name in domain_names:
            schedule.extend((name, batch) for batch in range(len(chunks[name])))
    elif sampling == "balanced":
        max_batches = max(len(chunks[name]) for name in domain_names)
        for name in domain_names:
            for batch in range(max_batches):
                schedule.append((name, batch % len(chunks[name])))
    else:
        raise ValueError(f"Unknown domain sampling mode: {sampling}")
    # Each batch receives a data-independent priority.  Filtering one domain
    # from a full schedule therefore leaves the retained batches in exactly the
    # same relative order as a leave-one-domain-out scratch run.
    schedule.sort(
        key=lambda item: (
            _stable_seed(seed, "schedule", item[0], item[1]),
            item[0],
            item[1],
        )
    )

    for name, batch_number in schedule:
        selected = chunks[name][batch_number]
        batch_seed = _stable_seed(seed, "batch", name, batch_number) % (2**63 - 1)
        yield (
            name,
            domains[name].x_train[selected],
            domains[name].y_train[selected],
            batch_seed,
        )


@dataclass
class TrainingResult:
    state_dict: TensorState
    domain_deltas: DomainDeltas | None
    history: list[dict[str, float]]
    elapsed_seconds: float
    optimization_seconds: float
    validation_seconds: float
    validation_evaluations: int
    optimizer_steps: int
    samples_seen: int
    best_epoch: int
    best_validation_loss: float
    checkpoint_bytes: int
    delta_bytes: int


@torch.inference_mode()
def validation_loss(
    model: nn.Module,
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    for name in domain_names:
        values = domains[name].x_val
        labels = domains[name].y_val
        for start in range(0, len(labels), batch_size):
            x = torch.from_numpy(values[start : start + batch_size]).to(device)
            y = torch.from_numpy(labels[start : start + batch_size]).long().to(device)
            logits = model(x)
            loss = criterion(logits, y)
            batch_count = len(y)
            total_loss += float(loss.item()) * batch_count
            correct += int((logits.argmax(dim=1) == y).sum().item())
            count += batch_count
    return total_loss / max(count, 1), correct / max(count, 1)


def train_model(
    model: nn.Module,
    domains: Mapping[str, DomainSplit],
    config: TrainingConfig,
    device: torch.device,
    seed: int,
    domain_names: Sequence[str] | None = None,
    track_domain_deltas: bool = False,
    deterministic: bool = True,
) -> TrainingResult:
    """Train on the union of selected domains and retain the selected checkpoint.

    When tracking is enabled, every pure-domain SGD parameter delta is added
    to that domain's cumulative buffer.  At any checkpoint the model parameters
    equal initialization plus the sum of these buffers (up to floating-point
    accumulation).  Subtracting one buffer is the amnesiac approximation used
    by :mod:`netflow_unlearning.unlearning`.
    """

    selected = list(domain_names or domains.keys())
    if not selected:
        raise ValueError("At least one training domain is required")
    seed_everything(seed, deterministic)
    model.to(device)
    optimizer = make_optimizer(model.parameters(), config)
    criterion = nn.CrossEntropyLoss(weight=fixed_class_weights(config, device))

    parameter_map = dict(model.named_parameters())
    deltas: DomainDeltas | None = None
    if track_domain_deltas:
        deltas = {
            domain: {
                name: torch.zeros_like(parameter, device=device)
                for name, parameter in parameter_map.items()
            }
            for domain in selected
        }

    best_state: TensorState | None = None
    best_deltas: DomainDeltas | None = None
    best_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    steps = 0
    samples = 0
    history: list[dict[str, float]] = []
    optimization_seconds = 0.0
    validation_seconds = 0.0
    validation_evaluations = 0

    synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_samples = 0
        epoch_optimization_started = time.perf_counter()
        for domain, x_np, y_np, batch_seed in iter_domain_batches(
            domains,
            selected,
            batch_size=config.batch_size,
            seed=seed + epoch * 1_000_003,
            sampling=config.domain_sampling,
        ):
            # A stable per-batch seed pairs dropout masks between the original
            # and retained-only counterfactual schedules.
            torch.manual_seed(batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(batch_seed)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if config.gradient_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)

            before: dict[str, torch.Tensor] | None = None
            if deltas is not None:
                before = {
                    name: parameter.detach().clone()
                    for name, parameter in parameter_map.items()
                }
            optimizer.step()
            if deltas is not None and before is not None:
                with torch.no_grad():
                    for name, parameter in parameter_map.items():
                        deltas[domain][name].add_(parameter.detach() - before[name])

            batch_count = len(y)
            epoch_loss += float(loss.item()) * batch_count
            epoch_samples += batch_count
            steps += 1
            samples += batch_count
        synchronize(device)
        optimization_seconds += time.perf_counter() - epoch_optimization_started

        should_validate = (
            config.checkpoint_selection == "early_stopping" or epoch == config.epochs
        )
        if should_validate:
            validation_started = time.perf_counter()
            val_loss, val_accuracy = validation_loss(
                model, domains, selected, criterion, device, config.batch_size
            )
            synchronize(device)
            validation_seconds += time.perf_counter() - validation_started
            validation_evaluations += 1
        else:
            val_loss, val_accuracy = math.nan, math.nan
        history.append(
            {
                "epoch": float(epoch),
                "training_loss": epoch_loss / max(epoch_samples, 1),
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }
        )
        if config.checkpoint_selection == "final":
            # Selecting the original epoch with a validation domain that is
            # later forgotten would itself retain that domain's influence.  A
            # fixed epoch budget avoids this non-parameter deletion channel.
            if epoch == config.epochs:
                best_loss = val_loss
                best_epoch = epoch
                best_state = cpu_state_dict(model)
                best_deltas = _cpu_deltas(deltas) if deltas is not None else None
        elif val_loss < best_loss - config.min_delta:
            best_loss = val_loss
            best_epoch = epoch
            best_state = cpu_state_dict(model)
            best_deltas = _cpu_deltas(deltas) if deltas is not None else None
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    synchronize(device)
    elapsed = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Training completed without producing a checkpoint")
    load_state_dict(model, best_state)
    delta_bytes = 0
    if best_deltas is not None:
        delta_bytes = sum(state_nbytes(state) for state in best_deltas.values())
    return TrainingResult(
        state_dict=best_state,
        domain_deltas=best_deltas,
        history=history,
        elapsed_seconds=elapsed,
        optimization_seconds=optimization_seconds,
        validation_seconds=validation_seconds,
        validation_evaluations=validation_evaluations,
        optimizer_steps=steps,
        samples_seen=samples,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        checkpoint_bytes=state_nbytes(best_state),
        delta_bytes=delta_bytes,
    )


@torch.inference_mode()
def predict_proba(
    model: nn.Module,
    values: np.ndarray,
    device: torch.device,
    batch_size: int = 1_024,
) -> np.ndarray:
    model.eval()
    model.to(device)
    outputs: list[np.ndarray] = []
    for start in range(0, len(values), batch_size):
        x = torch.from_numpy(values[start : start + batch_size]).to(device)
        probabilities = torch.softmax(model(x), dim=1)
        outputs.append(probabilities.detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)
