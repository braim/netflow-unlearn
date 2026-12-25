"""Comparative leave-one-NetFlow-domain-out unlearning experiment."""

from __future__ import annotations

import gc
import hashlib
import warnings
import json
import math
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ExperimentConfig, ModelConfig
from .data import DomainSplit, prepare_data
from .evaluation import (
    audit_verdicts,
    classification_metrics,
    linear_cka,
    loss_membership_attack,
    matched_membership_indices,
    paired_loss_mia_auc_gap,
    prediction_similarity,
)
from .models import build_model, parameter_count
from .resources import ResourceMonitor, ResourceUsage
from .training import (
    DomainDeltas,
    TrainingResult,
    cpu_state_dict,
    load_state_dict,
    predict_proba,
    resolve_device,
    seed_everything,
    train_model,
)
from .unlearning import (
    FisherEstimate,
    MethodResult,
    compute_diagonal_fisher,
    compute_domain_class_fisher_bank,
    compute_domain_fisher_bank,
    run_canonical_ssd,
    run_dc_ssd,
    run_retain_finetune,
    run_rollback_repair,
    run_scrub_r,
    ssd_threshold_preflight,
)
from .utils import log_step


PERFORMANCE_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "precision_attack",
    "recall_attack",
    "f1_attack",
    "roc_auc",
    "average_precision",
    "log_loss",
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _scenario_seed(base_seed: int, domain: str, purpose: str) -> int:
    payload = f"{base_seed}\x1f{domain}\x1f{purpose}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def _json_dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _aggregate_summary_across_seeds(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Aggregate each method separately; never mix distinct algorithms."""

    frame = pd.DataFrame(rows)
    group_columns = ["architecture", "forgotten_domain", "method"]
    value_columns = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column != "seed"
    ]
    output: list[dict[str, object]] = []
    for keys, group in frame.groupby(group_columns, sort=False):
        row: dict[str, object] = {
            "architecture": keys[0],
            "forgotten_domain": keys[1],
            "method": keys[2],
            "seed_count": int(group["seed"].nunique()),
        }
        for column in value_columns:
            values = group[column].astype(float).to_numpy()
            finite = values[np.isfinite(values)]
            row[f"{column}_valid_seed_count"] = int(len(finite))
            if not len(finite):
                row[f"{column}_mean"] = math.nan
                row[f"{column}_std"] = math.nan
                row[f"{column}_sem"] = math.nan
                row[f"{column}_ci95_lower"] = math.nan
                row[f"{column}_ci95_upper"] = math.nan
                continue
            mean = float(np.mean(finite))
            count = len(finite)
            if count >= 2:
                standard_deviation = float(np.std(finite, ddof=1))
                standard_error = standard_deviation / math.sqrt(count)
                from scipy.stats import t

                critical = float(t.ppf(0.975, df=count - 1))
            else:
                standard_deviation = math.nan
                standard_error = math.nan
                critical = math.nan
            row[f"{column}_mean"] = mean
            row[f"{column}_std"] = standard_deviation
            row[f"{column}_sem"] = standard_error
            row[f"{column}_ci95_lower"] = mean - critical * standard_error
            row[f"{column}_ci95_upper"] = mean + critical * standard_error
        output.append(row)
    return output


def _save_checkpoint(
    path: Path,
    state_dict: Mapping[str, torch.Tensor],
    metadata: Mapping[str, object],
    domain_deltas: DomainDeltas | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "state_dict": dict(state_dict),
        "metadata": dict(metadata),
    }
    if domain_deltas is not None:
        payload["domain_deltas"] = domain_deltas
    if initial_state is not None:
        payload["initial_state_dict"] = dict(initial_state)
    torch.save(payload, path)


def _resource_dict(prefix: str, usage: ResourceUsage | None) -> dict[str, object]:
    if usage is None:
        return {
            f"{prefix}_wall_seconds": math.nan,
            f"{prefix}_rss_start_bytes": math.nan,
            f"{prefix}_rss_peak_bytes": math.nan,
            f"{prefix}_rss_peak_increment_bytes": math.nan,
            f"{prefix}_accelerator_start_bytes": None,
            f"{prefix}_accelerator_peak_bytes": None,
            f"{prefix}_accelerator_peak_increment_bytes": None,
            f"{prefix}_accelerator_memory_status": "not_measured",
        }
    return {
        f"{prefix}_wall_seconds": usage.elapsed_seconds,
        f"{prefix}_rss_start_bytes": usage.rss_start_bytes,
        f"{prefix}_rss_peak_bytes": usage.rss_peak_bytes,
        f"{prefix}_rss_peak_increment_bytes": usage.rss_peak_increment_bytes,
        f"{prefix}_accelerator_start_bytes": usage.accelerator_start_bytes,
        f"{prefix}_accelerator_peak_bytes": usage.accelerator_peak_bytes,
        f"{prefix}_accelerator_peak_increment_bytes": (
            usage.accelerator_peak_increment_bytes
        ),
        f"{prefix}_accelerator_memory_status": usage.accelerator_memory_status,
    }


def _delta_reconstruction_error(
    initial: Mapping[str, torch.Tensor],
    final: Mapping[str, torch.Tensor],
    deltas: DomainDeltas,
) -> dict[str, float]:
    squared_error = 0.0
    squared_reference = 0.0
    max_abs = 0.0
    for name, start in initial.items():
        if name not in next(iter(deltas.values())):
            continue
        reconstructed = start.float().clone()
        for domain_delta in deltas.values():
            reconstructed.add_(domain_delta[name].float())
        target = final[name].float()
        error = reconstructed - target
        squared_error += float(torch.sum(error * error).item())
        squared_reference += float(torch.sum(target * target).item())
        if error.numel():
            max_abs = max(max_abs, float(error.abs().max().item()))
    l2 = math.sqrt(squared_error)
    return {
        "delta_reconstruction_l2": l2,
        "delta_reconstruction_relative_l2": l2
        / max(math.sqrt(squared_reference), 1e-12),
        "delta_reconstruction_max_abs": max_abs,
    }


def _aggregate_retained_rows(
    base: Mapping[str, object],
    model_name: str,
    per_domain_metrics: Mapping[str, Mapping[str, float]],
    retained: Sequence[str],
) -> dict[str, object]:
    row: dict[str, object] = dict(base)
    row.update(
        {
            "model": model_name,
            "evaluation_domain": "RETAINED_MACRO",
            "evaluation_scope": "retained_macro",
        }
    )
    for key in PERFORMANCE_KEYS:
        row[key] = float(np.mean([per_domain_metrics[name][key] for name in retained]))
    for key in (
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "samples",
    ):
        row[key] = float(np.sum([per_domain_metrics[name][key] for name in retained]))
    total_samples = sum(per_domain_metrics[name]["samples"] for name in retained)
    row["attack_rate"] = float(
        sum(
            per_domain_metrics[name]["attack_rate"]
            * per_domain_metrics[name]["samples"]
            for name in retained
        )
        / max(total_samples, 1.0)
    )
    return row


def _clear_accelerator(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _training_metadata(result: TrainingResult) -> dict[str, object]:
    return {
        "elapsed_seconds": result.elapsed_seconds,
        "optimization_seconds": result.optimization_seconds,
        "validation_seconds": result.validation_seconds,
        "validation_evaluations": result.validation_evaluations,
        "optimizer_steps": result.optimizer_steps,
        "samples_seen": result.samples_seen,
        "best_epoch": result.best_epoch,
        "best_validation_loss": result.best_validation_loss,
        "checkpoint_bytes": result.checkpoint_bytes,
        "domain_delta_bytes": result.delta_bytes,
    }


def _assert_state_equal(
    observed: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    context: str,
) -> None:
    if set(observed) != set(expected):
        raise RuntimeError(f"{context}: state keys differ")
    for name, value in observed.items():
        if not torch.equal(value.detach().cpu(), expected[name].detach().cpu()):
            raise RuntimeError(f"{context}: original state changed at {name}")


def _predict_state(
    architecture: str,
    state: Mapping[str, torch.Tensor],
    input_dim: int,
    model_config: ModelConfig,
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    forget_domain: str,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load one state, predict every test domain and forgotten training rows."""

    model = build_model(architecture, input_dim, model_config)
    load_state_dict(model, state)
    test_probabilities = {
        name: predict_proba(model, domains[name].x_test, device, batch_size)
        for name in domain_names
    }
    forgotten_train_probabilities = predict_proba(
        model, domains[forget_domain].x_train, device, batch_size
    )
    model.to("cpu")
    del model
    _clear_accelerator(device)
    for name, probabilities in test_probabilities.items():
        if not np.isfinite(probabilities).all():
            raise FloatingPointError(f"Non-finite test probability for {name}")
        if not np.allclose(probabilities.sum(1), 1.0, atol=1e-5):
            raise FloatingPointError(f"Probabilities do not sum to one for {name}")
    return test_probabilities, forgotten_train_probabilities


@torch.inference_mode()
def _extract_penultimate_features(
    model: torch.nn.Module,
    values: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Extract the representation immediately before the final classifier."""

    if not hasattr(model, "forward_features"):
        raise TypeError("Model must expose forward_features() for representation CKA")
    model.eval()
    model.to(device)
    chunks: list[np.ndarray] = []
    for start in range(0, len(values), batch_size):
        x = torch.from_numpy(values[start : start + batch_size]).to(device)
        features = model.forward_features(x)
        chunks.append(features.detach().cpu().numpy())
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    result = np.concatenate(chunks, axis=0)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite penultimate representation")
    return result


def _feature_state(
    architecture: str,
    state: Mapping[str, torch.Tensor],
    input_dim: int,
    model_config: ModelConfig,
    domains: Mapping[str, DomainSplit],
    domain_names: Sequence[str],
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Load one state and extract test-set penultimate representations by domain."""

    model = build_model(architecture, input_dim, model_config)
    load_state_dict(model, state)
    representations = {
        name: _extract_penultimate_features(model, domains[name].x_test, device, batch_size)
        for name in domain_names
    }
    model.to("cpu")
    del model
    _clear_accelerator(device)
    return representations


def _retained_validation_log_loss(
    architecture: str,
    state: Mapping[str, torch.Tensor],
    input_dim: int,
    model_config: ModelConfig,
    domains: Mapping[str, DomainSplit],
    retained: Sequence[str],
    device: torch.device,
    batch_size: int,
) -> float:
    """Mean cross-entropy on retained-domain validation rows (never test)."""

    from sklearn.metrics import log_loss

    model = build_model(architecture, input_dim, model_config)
    load_state_dict(model, state)
    labels = np.concatenate([domains[name].y_val for name in retained])
    probabilities = np.concatenate(
        [predict_proba(model, domains[name].x_val, device, batch_size) for name in retained]
    )
    model.to("cpu")
    del model
    _clear_accelerator(device)
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return float(log_loss(labels, probabilities, labels=[0, 1]))


IDENTITY_CHANGE_THRESHOLD = 1e-6


def _method_preparation_accounting(
    method: str,
    full_fisher: FisherEstimate | None,
    full_fisher_usage: ResourceUsage | None,
    dc_details: Mapping[str, object] | None,
    dc_usage: ResourceUsage | None,
    unbalanced_dc_details: Mapping[str, object] | None,
    unbalanced_dc_usage: ResourceUsage | None,
    delta_bytes: int,
) -> dict[str, object]:
    if method == "ssd_canonical" and full_fisher is not None:
        return {
            "offline_preparation_seconds": full_fisher.elapsed_seconds,
            "offline_preparation_samples": full_fisher.samples,
            "offline_preparation_batches": full_fisher.batches,
            "offline_preparation_storage_bytes": full_fisher.storage_bytes,
            "offline_preparation_kind": "full-training Fisher cache",
            **_resource_dict("offline_preparation", full_fisher_usage),
        }
    if method in {"dc_ssd", "dc_ssd_no_contrast"} and dc_details is not None:
        return {
            "offline_preparation_seconds": dc_details["elapsed_seconds"],
            "offline_preparation_samples": dc_details["samples_seen"],
            "offline_preparation_batches": dc_details["batches"],
            "offline_preparation_storage_bytes": dc_details["storage_bytes"],
            "offline_preparation_kind": "class-balanced per-domain Fisher bank",
            **_resource_dict("offline_preparation", dc_usage),
        }
    if method == "dc_ssd_no_class_balance" and unbalanced_dc_details is not None:
        return {
            "offline_preparation_seconds": unbalanced_dc_details["elapsed_seconds"],
            "offline_preparation_samples": unbalanced_dc_details["samples_seen"],
            "offline_preparation_batches": unbalanced_dc_details["batches"],
            "offline_preparation_storage_bytes": unbalanced_dc_details["storage_bytes"],
            "offline_preparation_kind": "empirical-weighted class-conditional per-domain Fisher bank",
            **_resource_dict("offline_preparation", unbalanced_dc_usage),
        }
    if method == "rollback_repair":
        return {
            "offline_preparation_seconds": math.nan,
            "offline_preparation_samples": 0,
            "offline_preparation_batches": 0,
            "offline_preparation_storage_bytes": delta_bytes,
            "offline_preparation_kind": (
                "domain update trace; incremental tracing time not separately measured"
            ),
            **_resource_dict("offline_preparation", None),
        }
    return {
        "offline_preparation_seconds": 0.0,
        "offline_preparation_samples": 0,
        "offline_preparation_batches": 0,
        "offline_preparation_storage_bytes": 0,
        "offline_preparation_kind": "none",
        **_resource_dict("offline_preparation", None),
    }


def run_experiment(config: ExperimentConfig, run_dir: str | Path | None = None) -> Path:
    """Run both architectures, all deletion domains, and every enabled method."""

    config.validate()
    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        destination = Path(config.runtime.output_dir) / stamp
    else:
        destination = Path(run_dir)
    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    config.to_json(destination / "resolved_config.json")

    device = resolve_device(config.runtime.device)
    environment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": str(device),
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "feature_schema_scope": (
            "predeclared" if config.data.common_features is not None else "observed"
        ),
        "transform_scope": (
            "stateless_data_independent"
            if config.data.scaler in {"fixed_log", "none"}
            else "learned_exploratory"
        ),
        "privacy_statement": "Membership attacks are empirical audits, not proofs.",
        "method_scope": (
            "Published SSD/SCRUB mechanisms are adapted to numerical NetFlow models; "
            "DC-SSD is the explicitly proposed method."
        ),
    }
    _json_dump(destination / "environment.json", environment)

    log_step(9,f"[data] preparing {len(config.data.datasets)} domains")
    prepared = prepare_data(config.data, destination / "data")
    domain_names = list(prepared.domains)
    ssd_preflight = ssd_threshold_preflight(prepared.domains, config.unlearning)
    _json_dump(destination / "ssd_threshold_preflight.json", ssd_preflight)
    unreachable = [row for row in ssd_preflight if row["structural_noop"]]
    if unreachable:
        warnings.warn(
            f"{len(unreachable)} SSD threshold/domain pairs cannot select weights "
            "under this batch estimator (up to rounding). They are retained as "
            "explicit identity controls; see ssd_threshold_preflight.json. "
            "No hyperparameter is changed automatically.",
            RuntimeWarning,
            stacklevel=2,
        )
    log_step(9,
        f"[data] {prepared.input_dim} predeclared common features; domains: "
        + ", ".join(domain_names)
    )

    all_metric_rows: list[dict[str, object]] = []
    all_similarity_rows: list[dict[str, object]] = []
    all_mia_rows: list[dict[str, object]] = []
    all_efficiency_rows: list[dict[str, object]] = []
    all_summary_rows: list[dict[str, object]] = []
    all_diagnostic_rows: list[dict[str, object]] = []
    expanded_methods = config.unlearning.expanded_methods()
    method_labels = [label for label, _, _ in expanded_methods]
    print(f"[methods] {method_labels}")

    for seed in config.training.seeds:
        for architecture in config.models.architectures:
            architecture_dir = destination / architecture / f"seed_{seed}"
            architecture_dir.mkdir(parents=True, exist_ok=True)
            log_step(9,f"------------- [original] architecture={architecture} seed={seed} ----------")

            seed_everything(seed, config.runtime.deterministic)
            original_model = build_model(
                architecture, prepared.input_dim, config.models
            )
            initial_state = cpu_state_dict(original_model)
            trace_updates = "rollback_repair" in config.unlearning.methods
            with ResourceMonitor(device) as original_monitor:
                original_result = train_model(
                    original_model,
                    prepared.domains,
                    config.training,
                    device,
                    seed,
                    domain_names=domain_names,
                    track_domain_deltas=trace_updates,
                    deterministic=config.runtime.deterministic,
                )
            assert original_monitor.result is not None
            delta_check: dict[str, float] = {}
            if trace_updates:
                if original_result.domain_deltas is None:
                    raise RuntimeError("Rollback baseline requires domain deltas")
                delta_check = _delta_reconstruction_error(
                    initial_state,
                    original_result.state_dict,
                    original_result.domain_deltas,
                )
                if delta_check["delta_reconstruction_relative_l2"] > 1e-4:
                    raise RuntimeError(
                        "Per-domain update bookkeeping failed reconstruction check: "
                        f"{delta_check}"
                    )

            original_metadata = {
                "architecture": architecture,
                "seed": seed,
                "input_dim": prepared.input_dim,
                "features": prepared.common_features,
                "training": _training_metadata(original_result),
                "delta_check": delta_check,
            }
            _save_checkpoint(
                architecture_dir / "original.pt",
                original_result.state_dict,
                original_metadata,
                domain_deltas=original_result.domain_deltas,
                initial_state=initial_state,
            )
            _write_rows(
                architecture_dir / "original_training_history.csv",
                original_result.history,
            )
            _json_dump(architecture_dir / "original_metadata.json", original_metadata)

            original_test_probs = {
                name: predict_proba(
                    original_model,
                    prepared.domains[name].x_test,
                    device,
                    config.training.batch_size * 4,
                )
                for name in domain_names
            }
            original_model.to("cpu")
            _clear_accelerator(device)
            original_train_probs: dict[str, np.ndarray] = {}

            full_fisher: FisherEstimate | None = None
            full_fisher_usage: ResourceUsage | None = None
            if "ssd_canonical" in config.unlearning.methods:
                print(f"[prepare] canonical SSD full Fisher: {architecture}, seed={seed}")
                with ResourceMonitor(device) as fisher_monitor:
                    full_fisher = compute_diagonal_fisher(
                        original_model,
                        prepared.domains,
                        domain_names,
                        config.unlearning.fisher_batch_size,
                        device,
                    )
                full_fisher_usage = fisher_monitor.result
                _assert_state_equal(
                    original_model.state_dict(),
                    original_result.state_dict,
                    "full Fisher preparation",
                )
                original_model.to("cpu")
                _clear_accelerator(device)

            fisher_bank: dict[str, FisherEstimate] | None = None
            dc_details: dict[str, object] | None = None
            dc_usage: ResourceUsage | None = None
            if {"dc_ssd", "dc_ssd_no_contrast"} & set(config.unlearning.methods):
                print(f"[prepare] class-balanced domain Fisher bank: {architecture}, seed={seed}")
                with ResourceMonitor(device) as dc_monitor:
                    fisher_bank, dc_details = compute_domain_class_fisher_bank(
                        original_model,
                        prepared.domains,
                        domain_names,
                        config.unlearning.fisher_batch_size,
                        device,
                    )
                dc_usage = dc_monitor.result
                _assert_state_equal(
                    original_model.state_dict(),
                    original_result.state_dict,
                    "DC-SSD Fisher preparation",
                )
                original_model.to("cpu")
                _clear_accelerator(device)

            unbalanced_fisher_bank: dict[str, FisherEstimate] | None = None
            unbalanced_dc_details: dict[str, object] | None = None
            unbalanced_dc_usage: ResourceUsage | None = None
            if "dc_ssd_no_class_balance" in config.unlearning.methods:
                print(f"[prepare] empirical-weighted class-conditional Fisher bank: {architecture}, seed={seed}")
                with ResourceMonitor(device) as unbalanced_dc_monitor:
                    unbalanced_fisher_bank, unbalanced_dc_details = compute_domain_fisher_bank(
                        original_model,
                        prepared.domains,
                        domain_names,
                        config.unlearning.fisher_batch_size,
                        device,
                    )
                unbalanced_dc_usage = unbalanced_dc_monitor.result
                _assert_state_equal(
                    original_model.state_dict(),
                    original_result.state_dict,
                    "empirical-weighted class-conditional DC-SSD Fisher preparation",
                )
                original_model.to("cpu")
                _clear_accelerator(device)

            preparation_metadata = {
                "canonical_ssd": (
                    {
                        "elapsed_seconds": full_fisher.elapsed_seconds,
                        "samples_seen": full_fisher.samples,
                        "batches": full_fisher.batches,
                        "storage_bytes": full_fisher.storage_bytes,
                    }
                    if full_fisher is not None
                    else None
                ),
                "dc_ssd_class_balanced_bank": dc_details,
                "dc_ssd_unbalanced_bank": unbalanced_dc_details,
                "warning": (
                    "Fisher caches are data-derived artifacts. A deployment must purge "
                    "the forgotten domain's cached entry after a deletion."
                ),
            }
            _json_dump(architecture_dir / "fisher_preparation.json", preparation_metadata)

            for forget_domain in domain_names:
                retained = [name for name in domain_names if name != forget_domain]
                scenario_dir = architecture_dir / f"forget_{_safe_name(forget_domain)}"
                scenario_dir.mkdir(parents=True, exist_ok=True)

                method_results: dict[str, MethodResult] = {}
                method_resources: dict[str, ResourceUsage] = {}
                method_base: dict[str, str] = {}
                for method_label, method, overrides in expanded_methods:
                    log_step(9, f"[forget] architecture={architecture} seed={seed} domain={forget_domain}  [method] {method_label}")
                    method_base[method_label] = method
                    seed_everything(seed, config.runtime.deterministic)
                    candidate = build_model(
                        architecture, prepared.input_dim, config.models
                    )
                    if method == "rollback_repair":
                        if original_result.domain_deltas is None:
                            raise RuntimeError("Missing update trace for rollback")
                        with ResourceMonitor(device) as method_monitor:
                            result = run_rollback_repair(
                                candidate,
                                original_result.state_dict,
                                original_result.domain_deltas,
                                forget_domain,
                                prepared.domains,
                                config.training,
                                config.unlearning,
                                device,
                                _scenario_seed(seed, forget_domain, method),
                            )
                    elif method in {"retain_finetune", "retain_finetune_timed"}:
                        # Both share one seed, so the timed run is the plain
                        # one continued for as long as SCRUB+R took.
                        budget = (
                            method_results["scrub_r"].elapsed_seconds
                            if method == "retain_finetune_timed"
                            else None
                        )
                        with ResourceMonitor(device) as method_monitor:
                            result = run_retain_finetune(
                                candidate,
                                original_result.state_dict,
                                forget_domain,
                                prepared.domains,
                                config.training,
                                config.unlearning,
                                device,
                                _scenario_seed(seed, forget_domain, "retain_finetune"),
                                time_budget_seconds=budget,
                                method_label=method_label,
                            )
                    elif method == "ssd_canonical":
                        if full_fisher is None:
                            raise RuntimeError("Canonical SSD full Fisher was not prepared")
                        with ResourceMonitor(device) as method_monitor:
                            result = run_canonical_ssd(
                                candidate,
                                original_result.state_dict,
                                full_fisher,
                                forget_domain,
                                prepared.domains,
                                config.unlearning,
                                device,
                                alpha=overrides.get("alpha"),
                                method_label=method_label,
                            )
                    elif method in {"dc_ssd", "dc_ssd_no_contrast"}:
                        if fisher_bank is None:
                            raise RuntimeError("Class-balanced DC-SSD Fisher bank was not prepared")
                        with ResourceMonitor(device) as method_monitor:
                            result = run_dc_ssd(
                                candidate,
                                original_result.state_dict,
                                fisher_bank,
                                forget_domain,
                                config.unlearning,
                                device,
                                method_label=method_label,
                                class_balanced=True,
                                contrastive=(method == "dc_ssd"),
                            )
                    elif method == "dc_ssd_no_class_balance":
                        if unbalanced_fisher_bank is None:
                            raise RuntimeError("Empirical-weighted class-conditional Fisher bank was not prepared")
                        with ResourceMonitor(device) as method_monitor:
                            result = run_dc_ssd(
                                candidate,
                                original_result.state_dict,
                                unbalanced_fisher_bank,
                                forget_domain,
                                config.unlearning,
                                device,
                                method_label=method_label,
                                class_balanced=False,
                                contrastive=True,
                            )
                    elif method == "scrub_r":
                        teacher = build_model(
                            architecture, prepared.input_dim, config.models
                        )
                        with ResourceMonitor(device) as method_monitor:
                            result = run_scrub_r(
                                candidate,
                                teacher,
                                original_result.state_dict,
                                forget_domain,
                                prepared.domains,
                                config.training,
                                config.unlearning,
                                device,
                                _scenario_seed(seed, forget_domain, method),
                                learning_rate=overrides.get("learning_rate"),
                                method_label=method_label,
                            )
                        teacher.to("cpu")
                        del teacher
                    else:
                        raise ValueError(f"Unknown unlearning method {method!r}")
                    assert method_monitor.result is not None
                    if result.method != method_label:
                        raise RuntimeError(
                            f"Method returned label {result.method!r}, expected {method_label!r}"
                        )
                    if any(not torch.isfinite(value).all() for value in result.state_dict.values()):
                        raise FloatingPointError(f"{method} produced non-finite weights")
                    _assert_state_equal(
                        original_result.state_dict,
                        cpu_state_dict(original_model),
                        f"after {method_label}",
                    )
                    change = float(result.diagnostics.get("parameter_change_l2", math.nan))
                    identity = all(
                        torch.equal(value, original_result.state_dict[name])
                        for name, value in result.state_dict.items()
                    )
                    result.diagnostics["is_identity_map"] = identity
                    result.diagnostics["is_near_identity"] = bool(change < IDENTITY_CHANGE_THRESHOLD)
                    if identity:
                        warnings.warn(
                            f"{method_label} left the model exactly unchanged "
                            f"(parameter_change_l2={change:.3g}). Interpret this "
                            "identity result against original-versus-gold differences.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    method_results[method_label] = result
                    method_resources[method_label] = method_monitor.result
                    candidate.to("cpu")
                    del candidate
                    _clear_accelerator(device)

                # Gold standard: same exact initialization and training protocol,
                # but the forgotten domain is absent from both training and validation.
                seed_everything(seed, config.runtime.deterministic)
                gold_model = build_model(
                    architecture, prepared.input_dim, config.models
                )
                load_state_dict(gold_model, initial_state)
                _assert_state_equal(
                    gold_model.state_dict(), initial_state, "gold initialization"
                )
                with ResourceMonitor(device) as retraining_monitor:
                    retraining_result = train_model(
                        gold_model,
                        prepared.domains,
                        config.training,
                        device,
                        seed,
                        domain_names=retained,
                        track_domain_deltas=False,
                        deterministic=config.runtime.deterministic,
                    )
                assert retraining_monitor.result is not None
                gold_model.to("cpu")
                _clear_accelerator(device)

                _save_checkpoint(
                    scenario_dir / "retrained_gold.pt",
                    retraining_result.state_dict,
                    {
                        "architecture": architecture,
                        "seed": seed,
                        "forgotten_domain": forget_domain,
                        "retained_domains": retained,
                        "training": _training_metadata(retraining_result),
                    },
                )
                _write_rows(
                    scenario_dir / "retrained_training_history.csv",
                    retraining_result.history,
                )
                for method, result in method_results.items():
                    _save_checkpoint(
                        scenario_dir / f"{method}.pt",
                        result.state_dict,
                        {
                            "architecture": architecture,
                            "seed": seed,
                            "forgotten_domain": forget_domain,
                            "method": method,
                            "elapsed_seconds": result.elapsed_seconds,
                            "diagnostics": result.diagnostics,
                        },
                    )
                    _json_dump(
                        scenario_dir / f"{method}_diagnostics.json",
                        result.diagnostics,
                    )
                    if result.history:
                        _write_rows(
                            scenario_dir / f"{method}_history.csv", result.history
                        )

                if forget_domain not in original_train_probs:
                    original_train_probs[forget_domain] = predict_proba(
                        original_model,
                        prepared.domains[forget_domain].x_train,
                        device,
                        config.training.batch_size * 4,
                    )
                    original_model.to("cpu")
                    _clear_accelerator(device)

                test_probabilities: dict[str, dict[str, np.ndarray]] = {
                    "original": original_test_probs
                }
                train_probabilities: dict[str, np.ndarray] = {
                    "original": original_train_probs[forget_domain]
                }
                for method, result in method_results.items():
                    test_probs, train_probs = _predict_state(
                        architecture,
                        result.state_dict,
                        prepared.input_dim,
                        config.models,
                        prepared.domains,
                        domain_names,
                        forget_domain,
                        device,
                        config.training.batch_size * 4,
                    )
                    test_probabilities[method] = test_probs
                    train_probabilities[method] = train_probs
                gold_test_probs, gold_train_probs = _predict_state(
                    architecture,
                    retraining_result.state_dict,
                    prepared.input_dim,
                    config.models,
                    prepared.domains,
                    domain_names,
                    forget_domain,
                    device,
                    config.training.batch_size * 4,
                )
                test_probabilities["retrained"] = gold_test_probs
                train_probabilities["retrained"] = gold_train_probs

                base: dict[str, object] = {
                    "architecture": architecture,
                    "seed": seed,
                    "forgotten_domain": forget_domain,
                }
                candidate_states: dict[str, Mapping[str, torch.Tensor]] = {
                    "original": original_result.state_dict,
                    **{label: result.state_dict for label, result in method_results.items()},
                    "retrained": retraining_result.state_dict,
                }
                retained_val_log_loss = {
                    name: _retained_validation_log_loss(
                        architecture,
                        state,
                        prepared.input_dim,
                        config.models,
                        prepared.domains,
                        retained,
                        device,
                        config.training.batch_size * 4,
                    )
                    for name, state in candidate_states.items()
                }
                model_order = ["original", *method_labels, "retrained"]
                scenario_metric_rows: list[dict[str, object]] = []
                metric_lookup: dict[str, dict[str, dict[str, float]]] = {}
                for model_name in model_order:
                    by_domain = test_probabilities[model_name]
                    metric_lookup[model_name] = {}
                    for evaluation_domain in domain_names:
                        measured = classification_metrics(
                            prepared.domains[evaluation_domain].y_test,
                            by_domain[evaluation_domain],
                        )
                        metric_lookup[model_name][evaluation_domain] = measured
                        row = dict(base)
                        row.update(
                            {
                                "model": model_name,
                                "evaluation_domain": evaluation_domain,
                                "evaluation_scope": (
                                    "forgotten"
                                    if evaluation_domain == forget_domain
                                    else "retained"
                                ),
                                **measured,
                            }
                        )
                        scenario_metric_rows.append(row)
                    scenario_metric_rows.append(
                        _aggregate_retained_rows(
                            base, model_name, metric_lookup[model_name], retained
                        )
                    )

                gold_test_features = _feature_state(
                    architecture,
                    retraining_result.state_dict,
                    prepared.input_dim,
                    config.models,
                    prepared.domains,
                    domain_names,
                    device,
                    config.training.batch_size * 4,
                )
                scenario_similarity_rows: list[dict[str, object]] = []
                for candidate_name in model_order[:-1]:
                    candidate_test_features = _feature_state(
                        architecture,
                        candidate_states[candidate_name],
                        prepared.input_dim,
                        config.models,
                        prepared.domains,
                        domain_names,
                        device,
                        config.training.batch_size * 4,
                    )
                    for evaluation_domain in domain_names:
                        similarity = prediction_similarity(
                            test_probabilities[candidate_name][evaluation_domain],
                            test_probabilities["retrained"][evaluation_domain],
                        )
                        representation_cka = linear_cka(
                            candidate_test_features[evaluation_domain],
                            gold_test_features[evaluation_domain],
                        )
                        candidate_metrics = metric_lookup[candidate_name][evaluation_domain]
                        gold_metrics = metric_lookup["retrained"][evaluation_domain]
                        row = dict(base)
                        row.update(
                            {
                                "candidate_model": candidate_name,
                                "evaluation_domain": evaluation_domain,
                                "evaluation_scope": (
                                    "forgotten"
                                    if evaluation_domain == forget_domain
                                    else "retained"
                                ),
                                **similarity,
                                "linear_cka_to_retrained": representation_cka,
                                "f1_gap_to_retrained": candidate_metrics["f1_attack"]
                                - gold_metrics["f1_attack"],
                                "roc_auc_gap_to_retrained": candidate_metrics["roc_auc"]
                                - gold_metrics["roc_auc"],
                                "log_loss_gap_to_retrained": candidate_metrics["log_loss"]
                                - gold_metrics["log_loss"],
                            }
                        )
                        scenario_similarity_rows.append(row)
                    del candidate_test_features
                del gold_test_features

                member_indices, nonmember_indices, _ = matched_membership_indices(
                    prepared.domains[forget_domain].y_train,
                    prepared.domains[forget_domain].y_test,
                    config.attack.max_samples_per_class,
                    _scenario_seed(seed, forget_domain, "mia-sample"),
                )
                scenario_mia_rows: list[dict[str, object]] = []
                for model_name in model_order:
                    attack = loss_membership_attack(
                        prepared.domains[forget_domain].y_train,
                        train_probabilities[model_name],
                        prepared.domains[forget_domain].y_test,
                        test_probabilities[model_name][forget_domain],
                        config.attack.max_samples_per_class,
                        config.attack.fixed_fpr,
                        _scenario_seed(seed, forget_domain, "mia-bootstrap"),
                        bootstrap_repetitions=config.attack.bootstrap_repetitions,
                        confidence_level=config.attack.confidence_level,
                        member_indices=member_indices,
                        nonmember_indices=nonmember_indices,
                        member_group_ids=(
                            prepared.domains[forget_domain].train_group_ids
                            if config.data.split_strategy == "group_stratified" else None
                        ),
                        nonmember_group_ids=(
                            prepared.domains[forget_domain].test_group_ids
                            if config.data.split_strategy == "group_stratified" else None
                        ),
                    )
                    row = dict(base)
                    if config.data.split_strategy == "group_stratified" and (
                        attack["mia_bootstrap_unit"] != "conversation_group"
                        or attack["mia_learned_split_unit"] != "conversation_group"
                    ):
                        raise RuntimeError("Grouped data requires a group-aware membership audit")
                    row.update({"model": model_name, **attack})
                    scenario_mia_rows.append(row)
                mia_lookup = {str(row["model"]): row for row in scenario_mia_rows}
                mia_lookup["retrained"].update(
                    {
                        "mia_auc_gap_to_retrained": 0.0,
                        "mia_auc_gap_to_retrained_ci_lower": 0.0,
                        "mia_auc_gap_to_retrained_ci_upper": 0.0,
                    }
                )
                for model_name in model_order[:-1]:
                    paired_gap = paired_loss_mia_auc_gap(
                        prepared.domains[forget_domain].y_train,
                        train_probabilities[model_name],
                        train_probabilities["retrained"],
                        prepared.domains[forget_domain].y_test,
                        test_probabilities[model_name][forget_domain],
                        test_probabilities["retrained"][forget_domain],
                        member_indices,
                        nonmember_indices,
                        config.attack.fixed_fpr,
                        config.attack.bootstrap_repetitions,
                        config.attack.confidence_level,
                        _scenario_seed(seed, forget_domain, "mia-paired-gap"),
                        member_group_ids=(
                            prepared.domains[forget_domain].train_group_ids
                            if config.data.split_strategy == "group_stratified" else None
                        ),
                        nonmember_group_ids=(
                            prepared.domains[forget_domain].test_group_ids
                            if config.data.split_strategy == "group_stratified" else None
                        ),
                    )
                    if config.data.split_strategy == "group_stratified" and (
                        paired_gap["mia_gap_bootstrap_unit"] != "conversation_group"
                    ):
                        raise RuntimeError("Paired membership intervals must resample groups")
                    mia_lookup[model_name].update(paired_gap)

                retained_macro = {
                    str(row["model"]): row
                    for row in scenario_metric_rows
                    if row["evaluation_scope"] == "retained_macro"
                }
                forgotten_rows = {
                    str(row["model"]): row
                    for row in scenario_metric_rows
                    if row["evaluation_scope"] == "forgotten"
                }
                scenario_efficiency_rows: list[dict[str, object]] = []
                scenario_summary_rows: list[dict[str, object]] = []
                for method, result in method_results.items():
                    preparation = _method_preparation_accounting(
                        method_base[method],
                        full_fisher,
                        full_fisher_usage,
                        dc_details,
                        dc_usage,
                        unbalanced_dc_details,
                        unbalanced_dc_usage,
                        original_result.delta_bytes,
                    )
                    efficiency: dict[str, object] = {
                        **base,
                        "method": method,
                        "device": str(device),
                        "parameter_count": parameter_count(original_model),
                        "checkpoint_bytes": original_result.checkpoint_bytes,
                        "original_training_optimizer_steps": original_result.optimizer_steps,
                        "original_training_samples_seen": original_result.samples_seen,
                        "online_optimizer_steps": result.optimizer_steps,
                        "online_gradient_sample_exposures": result.gradient_sample_exposures,
                        "online_unique_forget_samples": result.unique_forget_samples,
                        "online_unique_retain_samples": result.unique_retain_samples,
                        "online_selection_inference_samples": result.selection_inference_samples,
                        "online_temporary_storage_bytes": result.temporary_storage_bytes,
                        "online_seconds": result.elapsed_seconds,
                        "online_optimization_seconds": result.optimization_seconds,
                        "full_retraining_optimizer_steps": retraining_result.optimizer_steps,
                        "full_retraining_samples_seen": retraining_result.samples_seen,
                        "full_retraining_optimization_seconds": retraining_result.optimization_seconds,
                        "full_retraining_validation_seconds": retraining_result.validation_seconds,
                        **preparation,
                        **_resource_dict("original_training", original_monitor.result),
                        **_resource_dict("online_unlearning", method_resources[method]),
                        **_resource_dict("full_retraining", retraining_monitor.result),
                    }
                    efficiency["online_speedup_vs_retraining_optimization"] = float(
                        retraining_result.optimization_seconds
                        / max(result.elapsed_seconds, 1e-12)
                    )
                    efficiency["monitor_scope_speedup_vs_retraining"] = (
                        retraining_monitor.result.elapsed_seconds
                        / max(method_resources[method].elapsed_seconds, 1e-12)
                    )
                    efficiency["gradient_exposure_reduction_fraction"] = float(
                        1.0
                        - result.gradient_sample_exposures
                        / max(retraining_result.samples_seen, 1)
                    )
                    scenario_efficiency_rows.append(efficiency)

                    forgotten_similarity = next(
                        row
                        for row in scenario_similarity_rows
                        if row["candidate_model"] == method
                        and row["evaluation_domain"] == forget_domain
                    )
                    retained_similarity_rows = [
                        row
                        for row in scenario_similarity_rows
                        if row["candidate_model"] == method
                        and row["evaluation_domain"] in retained
                    ]
                    diagnostics = result.diagnostics
                    retained_f1_gap = abs(
                        retained_macro[method]["f1_attack"]
                        - retained_macro["retrained"]["f1_attack"]
                    )
                    mia_auc_gap = abs(float(mia_lookup[method]["mia_auc_gap_to_retrained"]))
                    summary: dict[str, object] = {
                        **base,
                        "method": method,
                        "base_method": method_base[method],
                        "original_retained_validation_log_loss": retained_val_log_loss["original"],
                        "method_retained_validation_log_loss": retained_val_log_loss[method],
                        "retrained_retained_validation_log_loss": retained_val_log_loss["retrained"],
                        "is_identity_map": diagnostics.get("is_identity_map", False),
                        "is_near_identity": diagnostics.get("is_near_identity", False),
                        "ssd_selection_status": diagnostics.get("selection_status"),
                        "ssd_structural_noop": diagnostics.get("structural_noop"),
                        "ssd_batch_ratio_upper_bound": diagnostics.get(
                            "batch_normalized_ratio_upper_bound", math.nan
                        ),
                        "original_retained_macro_f1": retained_macro["original"]["f1_attack"],
                        "method_retained_macro_f1": retained_macro[method]["f1_attack"],
                        "retrained_retained_macro_f1": retained_macro["retrained"]["f1_attack"],
                        "original_retained_macro_roc_auc": retained_macro["original"]["roc_auc"],
                        "method_retained_macro_roc_auc": retained_macro[method]["roc_auc"],
                        "retrained_retained_macro_roc_auc": retained_macro["retrained"]["roc_auc"],
                        "original_forgotten_f1": forgotten_rows["original"]["f1_attack"],
                        "method_forgotten_f1": forgotten_rows[method]["f1_attack"],
                        "retrained_forgotten_f1": forgotten_rows["retrained"]["f1_attack"],
                        "original_forgotten_roc_auc": forgotten_rows["original"]["roc_auc"],
                        "method_forgotten_roc_auc": forgotten_rows[method]["roc_auc"],
                        "retrained_forgotten_roc_auc": forgotten_rows["retrained"]["roc_auc"],
                        "original_mia_auc": mia_lookup["original"]["mia_loss_auc"],
                        "method_mia_auc": mia_lookup[method]["mia_loss_auc"],
                        "retrained_mia_auc": mia_lookup["retrained"]["mia_loss_auc"],
                        "method_abs_mia_auc_gap_from_retrained": mia_auc_gap,
                        "method_abs_retained_f1_gap_from_retrained": retained_f1_gap,
                        **audit_verdicts(mia_auc_gap, retained_f1_gap),
                        "method_forgotten_prediction_agreement_with_retrained": forgotten_similarity[
                            "prediction_agreement"
                        ],
                        "method_forgotten_js_divergence_from_retrained": forgotten_similarity[
                            "mean_jensen_shannon_divergence"
                        ],
                        "method_forgotten_linear_cka_to_retrained": forgotten_similarity[
                            "linear_cka_to_retrained"
                        ],
                        "method_retained_macro_linear_cka_to_retrained": float(
                            np.mean([row["linear_cka_to_retrained"] for row in retained_similarity_rows])
                        ),
                        "method_forgotten_abs_f1_gap_from_retrained": abs(
                            float(forgotten_similarity["f1_gap_to_retrained"])
                        ),
                        "online_seconds": result.elapsed_seconds,
                        "full_retraining_optimization_seconds": retraining_result.optimization_seconds,
                        "online_speedup_vs_retraining_optimization": efficiency[
                            "online_speedup_vs_retraining_optimization"
                        ],
                        "selected_parameter_fraction": diagnostics.get(
                            "selected_parameter_fraction", math.nan
                        ),
                        "fisher_cosine_similarity": diagnostics.get(
                            "reference_forget_fisher_cosine_similarity", math.nan
                        ),
                        "parameter_change_l2": diagnostics.get(
                            "parameter_change_l2", math.nan
                        ),
                    }
                    scenario_summary_rows.append(summary)

                    diagnostic_row = {
                        **base,
                        "method": method,
                        "base_method": method_base[method],
                        **{
                            key: value
                            for key, value in diagnostics.items()
                            if not isinstance(value, (dict, list))
                        },
                    }
                    all_diagnostic_rows.append(diagnostic_row)

                _write_rows(
                    scenario_dir / "classification_metrics.csv", scenario_metric_rows
                )
                _write_rows(
                    scenario_dir / "gold_similarity.csv", scenario_similarity_rows
                )
                _write_rows(
                    scenario_dir / "membership_inference.csv", scenario_mia_rows
                )
                _write_rows(scenario_dir / "efficiency.csv", scenario_efficiency_rows)
                _write_rows(scenario_dir / "summary.csv", scenario_summary_rows)

                if config.runtime.save_predictions:
                    arrays: dict[str, np.ndarray] = {}
                    for model_name, by_domain in test_probabilities.items():
                        for domain_name, probabilities in by_domain.items():
                            arrays[f"{model_name}__{_safe_name(domain_name)}__test"] = probabilities
                    for model_name, probabilities in train_probabilities.items():
                        arrays[f"{model_name}__{_safe_name(forget_domain)}__train"] = probabilities
                    split = prepared.domains[forget_domain]
                    arrays["forgotten_train_record_ids"] = split.train_record_ids
                    arrays["forgotten_test_record_ids"] = split.test_record_ids
                    arrays["forgotten_train_labels"] = split.y_train
                    arrays["forgotten_test_labels"] = split.y_test
                    arrays["mia_member_indices"] = member_indices
                    arrays["mia_nonmember_indices"] = nonmember_indices
                    np.savez_compressed(scenario_dir / "predictions.npz", **arrays)

                all_metric_rows.extend(scenario_metric_rows)
                all_similarity_rows.extend(scenario_similarity_rows)
                all_mia_rows.extend(scenario_mia_rows)
                all_efficiency_rows.extend(scenario_efficiency_rows)
                all_summary_rows.extend(scenario_summary_rows)
                del method_results, test_probabilities, train_probabilities, gold_model
                _clear_accelerator(device)

            del original_model, original_test_probs, original_train_probs
            del full_fisher, fisher_bank, unbalanced_fisher_bank
            _clear_accelerator(device)

    deletion_scenarios = (
        len(config.models.architectures)
        * len(config.training.seeds)
        * len(domain_names)
    )
    method_scenarios = deletion_scenarios * len(method_labels)
    model_count = len(method_labels) + 2  # original + methods + gold
    expected_counts = {
        "classification": deletion_scenarios * model_count * (len(domain_names) + 1),
        "similarity": deletion_scenarios * (model_count - 1) * len(domain_names),
        "membership": deletion_scenarios * model_count,
        "efficiency": method_scenarios,
        "diagnostics": method_scenarios,
        "summary": method_scenarios,
    }
    row_collections = {
        "classification": all_metric_rows,
        "similarity": all_similarity_rows,
        "membership": all_mia_rows,
        "efficiency": all_efficiency_rows,
        "diagnostics": all_diagnostic_rows,
        "summary": all_summary_rows,
    }
    uniqueness_keys = {
        "classification": [
            "architecture", "seed", "forgotten_domain", "model", "evaluation_domain"
        ],
        "similarity": [
            "architecture", "seed", "forgotten_domain", "candidate_model",
            "evaluation_domain"
        ],
        "membership": ["architecture", "seed", "forgotten_domain", "model"],
        "efficiency": ["architecture", "seed", "forgotten_domain", "method"],
        "diagnostics": ["architecture", "seed", "forgotten_domain", "method"],
        "summary": ["architecture", "seed", "forgotten_domain", "method"],
    }
    for table_name, rows in row_collections.items():
        if len(rows) != expected_counts[table_name]:
            raise RuntimeError(
                f"{table_name} produced {len(rows)} rows; expected "
                f"{expected_counts[table_name]}"
            )
        if pd.DataFrame(rows).duplicated(uniqueness_keys[table_name]).any():
            raise RuntimeError(f"{table_name} contains duplicate scenario rows")

    _write_rows(destination / "all_classification_metrics.csv", all_metric_rows)
    _write_rows(destination / "all_gold_similarity.csv", all_similarity_rows)
    _write_rows(destination / "all_membership_inference.csv", all_mia_rows)
    _write_rows(destination / "all_efficiency.csv", all_efficiency_rows)
    _write_rows(destination / "all_method_diagnostics.csv", all_diagnostic_rows)
    _write_rows(destination / "summary.csv", all_summary_rows)
    _write_rows(
        destination / "summary_aggregated.csv",
        _aggregate_summary_across_seeds(all_summary_rows),
    )
    _json_dump(
        destination / "completed.json",
        {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "architectures": config.models.architectures,
            "seeds": config.training.seeds,
            "forgotten_domains": domain_names,
            "methods": method_labels,
            "base_methods": config.unlearning.methods,
            "deletion_scenarios": deletion_scenarios,
            "method_scenarios": len(all_summary_rows),
        },
    )
    print(f"\n[done] results written to {destination}")
    return destination
