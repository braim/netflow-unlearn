"""Shared parts of the optional stages that extend a finished run.

A stage reads the models saved by a run and writes only to its own folder
inside that run, so it can be added later and never changes the main results.
Starting an interrupted stage again continues after its last finished unit.
"""

from __future__ import annotations

import json
import math
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import ExperimentConfig
from .data import DomainSplit, PreparedData, prepare_data
from .evaluation import (
    classification_metrics,
    matched_membership_indices,
    membership_auc,
    prediction_similarity,
)
from .experiment import (
    _clear_accelerator,
    _json_dump,
    _safe_name,
    _scenario_seed,
    _write_rows,
)
from .models import build_model
from .training import (
    TensorState,
    load_state_dict,
    predict_proba,
    resolve_device,
    seed_everything,
)
from .utils import log_step

ORIGINAL = "original"
RETRAINED = "retrained"
ALL_DOMAINS = "ALL"

Rows = list[dict[str, object]]


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; this needs a complete run")
    return torch.load(path, map_location="cpu", weights_only=True)


def is_divergence(error: Exception) -> bool:
    return isinstance(error, FloatingPointError) or "non-finite" in str(error).lower()


def check_same_data(prepared: PreparedData, run_dir: Path) -> None:
    """Refuse to continue on data that differs from what the run was trained on."""

    manifest = json.loads((run_dir / "data" / "split_manifest.json").read_text("utf-8"))
    if list(manifest["domains"]) != list(prepared.domains):
        raise RuntimeError("Domains differ from the original run")
    for name, split in prepared.domains.items():
        expected = manifest["domains"][name]["sample_fingerprint_sha256"]
        if prepared.sample_fingerprints[name] != expected:
            raise RuntimeError(f"{name}: data differs from the original run")
        with np.load(run_dir / "data" / f"{_safe_name(name)}_split_indices.npz") as saved:
            for key, observed in (
                ("train", split.train_indices),
                ("validation", split.val_indices),
                ("test", split.test_indices),
            ):
                if not np.array_equal(saved[key], observed):
                    raise RuntimeError(f"{name}: {key} split differs from the original run")


@dataclass
class FinishedRun:
    """A completed run: its settings, its saved models and (on first use) its data."""

    path: Path
    config: ExperimentConfig
    device: torch.device

    @classmethod
    def open(
        cls, source: FinishedRun | str | Path, device: str | None = None
    ) -> FinishedRun:
        if isinstance(source, cls):
            return source
        path = Path(source).expanduser().resolve()
        if not (path / "completed.json").exists():
            raise FileNotFoundError(f"{path} is not a completed run")
        config = ExperimentConfig.from_json(path / "resolved_config.json")
        return cls(path, config, resolve_device(device or config.runtime.device))

    @cached_property
    def prepared(self) -> PreparedData:
        prepared = prepare_data(self.config.data)
        check_same_data(prepared, self.path)
        return prepared

    @property
    def domains(self) -> dict[str, DomainSplit]:
        return self.prepared.domains

    @property
    def hardware(self) -> dict[str, object]:
        return {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(self.device),
            "cuda_device": (
                torch.cuda.get_device_name(self.device)
                if self.device.type == "cuda"
                else None
            ),
        }

    @property
    def models(self) -> list[tuple[str, int]]:
        """Every (architecture, seed), in the order of the main run."""

        return [
            (architecture, seed)
            for seed in self.config.training.seeds
            for architecture in self.config.models.architectures
        ]

    @property
    def method_labels(self) -> list[str]:
        return [label for label, _, _ in self.config.unlearning.expanded_methods()]

    def folder(self, architecture: str, seed: int) -> Path:
        return self.path / architecture / f"seed_{seed}"

    def original(self, architecture: str, seed: int) -> dict:
        """Everything saved with the original model, including its initial weights."""

        path = self.folder(architecture, seed) / "original.pt"
        payload = load_checkpoint(path)
        if payload["metadata"]["features"] != self.prepared.common_features:
            raise RuntimeError(f"{path}: checkpoint features differ from the data")
        return payload

    def state(
        self, architecture: str, seed: int, forgotten: str, model: str
    ) -> TensorState:
        """Weights of the original, retrained or unlearned model of one deletion."""

        if model == ORIGINAL:
            return self.original(architecture, seed)["state_dict"]
        name = "retrained_gold" if model == RETRAINED else model
        scenario = self.folder(architecture, seed) / f"forget_{_safe_name(forgotten)}"
        return load_checkpoint(scenario / f"{name}.pt")["state_dict"]

    def new_model(
        self, architecture: str, seed: int, state: Mapping[str, torch.Tensor] | None = None
    ) -> nn.Module:
        seed_everything(seed, self.config.runtime.deterministic)
        model = build_model(architecture, self.prepared.input_dim, self.config.models)
        if state is not None:
            load_state_dict(model, state)
        return model

    def predict(
        self,
        architecture: str,
        state: Mapping[str, torch.Tensor],
        arrays: Mapping[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Class probabilities of one set of weights on several feature arrays."""

        model = build_model(architecture, self.prepared.input_dim, self.config.models)
        load_state_dict(model, state)
        size = self.config.training.batch_size * 4
        output = {
            name: predict_proba(model, values, self.device, size)
            for name, values in arrays.items()
        }
        if not all(np.isfinite(values).all() for values in output.values()):
            raise FloatingPointError("Non-finite predictions")
        return output


@dataclass
class Outcome:
    """Test results of one model and its answers on the audited deleted flows."""

    metrics: dict[str, dict[str, float]]
    probabilities: dict[str, np.ndarray]
    deleted_probabilities: np.ndarray
    mia_auc: float

    def macro(self, names: Sequence[str], key: str) -> float:
        return float(np.mean([self.metrics[name][key] for name in names]))

    def js_divergence(self, other: Outcome, names: Sequence[str]) -> float:
        return float(np.mean([
            _js(self.probabilities[name], other.probabilities[name]) for name in names
        ]))

    def deleted_js_divergence(self, other: Outcome) -> float:
        return _js(self.deleted_probabilities, other.deleted_probabilities)


def _js(left: np.ndarray, right: np.ndarray) -> float:
    return prediction_similarity(left, right)["mean_jensen_shannon_divergence"]


class Evaluator:
    """Evaluates models on every test set and audits one deletion.

    ``deleted`` holds the deleted training flows and unseen flows like them. For
    a whole network the audited rows are the ones the main run audited.
    """

    def __init__(
        self,
        run: FinishedRun,
        architecture: str,
        seed: int,
        target: str,
        deleted: DomainSplit,
        purpose: str = "mia-sample",
    ) -> None:
        self.run = run
        self.architecture = architecture
        members, nonmembers, _ = matched_membership_indices(
            deleted.y_train,
            deleted.y_test,
            run.config.attack.max_samples_per_class,
            _scenario_seed(seed, target, purpose),
        )
        self.member_labels = deleted.y_train[members]
        self.nonmember_labels = deleted.y_test[nonmembers]
        self.audited = {
            "members": deleted.x_train[members],
            "nonmembers": deleted.x_test[nonmembers],
        }

    def __call__(self, state: Mapping[str, torch.Tensor]) -> Outcome:
        domains = self.run.domains
        tests = {name: split.x_test for name, split in domains.items()}
        probabilities = self.run.predict(self.architecture, state, tests)
        audited = self.run.predict(self.architecture, state, self.audited)
        return Outcome(
            metrics={
                name: classification_metrics(domains[name].y_test, probabilities[name])
                for name in domains
            },
            probabilities=probabilities,
            deleted_probabilities=audited["members"],
            mia_auc=membership_auc(
                self.member_labels, audited["members"],
                self.nonmember_labels, audited["nonmembers"],
            ),
        )


def aggregate_across_seeds(
    frame: pd.DataFrame, keys: Sequence[str], overall: str | None = None
) -> pd.DataFrame:
    """Average within each seed first; only seeds count as replicates.

    With ``overall`` (one of the keys) the table starts with rows averaged over
    that key, marked ``ALL``.
    """

    from scipy.stats import t

    frame = frame.copy()
    for column in [name for name in frame if name.startswith("audit_")]:
        frame[f"{column}_pass_rate"] = (frame.pop(column) == "pass").astype(float)
    if "status" in frame:
        frame["completed_rate"] = (frame["status"] == "ok").astype(float)
    if overall is not None:
        frame = pd.concat(
            [frame.assign(**{overall: ALL_DOMAINS}), frame], ignore_index=True
        )
    values = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in {*keys, "seed"}
    ]
    per_seed = frame.groupby([*keys, "seed"], sort=False)[values].mean().reset_index()
    rows = []
    for group_key, group in per_seed.groupby(list(keys), sort=False):
        row: dict[str, object] = dict(zip(keys, group_key, strict=True))
        row["seed_count"] = len(group)
        for column in values:
            finite = group[column].dropna().to_numpy(dtype=float)
            row[f"{column}_mean"] = float(finite.mean()) if len(finite) else math.nan
            half = math.nan
            if len(finite) > 1:
                half = float(
                    t.ppf(0.975, len(finite) - 1)
                    * finite.std(ddof=1) / math.sqrt(len(finite))
                )
            row[f"{column}_ci95_half_width"] = half
        rows.append(row)
    return pd.DataFrame(rows)


def run_stage(
    run: FinishedRun,
    name: str,
    settings: Mapping[str, object],
    units: Mapping[str, Callable[[Path], Mapping[str, Rows]]],
    summarize: Callable[[dict[str, pd.DataFrame]], Mapping[str, pd.DataFrame]],
) -> Path:
    """Run a stage in the folder ``name`` of the run.

    Each unit receives its own subfolder and returns tables. The tables of all
    units are combined, and ``summarize`` derives the final ones from them.
    """

    folder = run.path / name
    if (folder / "completed.json").exists():
        raise FileExistsError(f"{folder} is already complete")
    settings = json.loads(json.dumps({**settings, "hardware": run.hardware}))
    settings_path = folder / "settings.json"
    if not settings_path.exists():
        _json_dump(settings_path, settings)
    elif json.loads(settings_path.read_text("utf-8")) != settings:
        raise RuntimeError(
            f"{folder} was started with different options or hardware; "
            "repeat those, or move the folder away to start again"
        )

    for unit, work in units.items():
        destination = folder / unit
        if (destination / "done.json").exists():
            log_step(9, f"[{name}] {unit} already done")
            continue
        log_step(9, f"[{name}] {unit}")
        tables = {table: rows for table, rows in work(destination).items() if rows}
        for table, rows in tables.items():
            _write_rows(destination / f"{table}.csv", rows)
        _json_dump(destination / "done.json", {"tables": sorted(tables)})
        _clear_accelerator(run.device)

    parts: dict[str, list[pd.DataFrame]] = {}
    for unit in units:
        done = json.loads((folder / unit / "done.json").read_text("utf-8"))
        for table in done["tables"]:
            parts.setdefault(table, []).append(
                pd.read_csv(folder / unit / f"{table}.csv", float_precision="round_trip")
            )
    combined = {table: pd.concat(frames, ignore_index=True) for table, frames in parts.items()}
    for table, frame in {**combined, **summarize(combined)}.items():
        frame.to_csv(folder / f"{table}.csv", index=False)
    _json_dump(
        folder / "completed.json",
        {"completed_utc": datetime.now(timezone.utc).isoformat(), **settings},
    )
    print(f"[done] {name} results written to {folder}")
    return folder
