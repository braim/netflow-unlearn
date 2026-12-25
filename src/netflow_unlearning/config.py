"""Typed JSON configuration for the NetFlow unlearning experiment."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info < (3, 10):
    raise RuntimeError("This notebook requires Python 3.10 or newer")

# Publicly specified NF-v3 behavioural fields.  The list is fixed before any
# experiment is loaded, so a forgotten domain cannot influence feature
# selection.  Direct identifiers, ports, and absolute timestamps are excluded;
# FLOW_DURATION and BYTES_PER_PKT are deterministic derived fields.
# DNS_QUERY_ID is deliberately excluded: it is a 16-bit DNS transaction
# identifier chosen by the resolver, not a behavioural flow statistic, and a
# capture tool's ID generator can act as a dataset fingerprint.
PUBLIC_V3_MODEL_FEATURES = [
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DURATION_IN",
    "DURATION_OUT",
    "MIN_TTL",
    "MAX_TTL",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
    "BYTES_PER_PKT",
]


@dataclass
class DatasetConfig:
    """One standardized NetFlow domain.

    ``path`` may name a CSV/Parquet file, a directory, or a glob.  When it does
    not resolve locally, ``kaggle_slug`` is used (if downloads are enabled).
    ``file_pattern`` is applied inside a directory or downloaded Kaggle folder;
    it is especially useful when one download contains multiple datasets.
    ``sample_rows`` is ``None`` to inherit ``DataConfig.sample_rows_per_dataset``,
    ``0`` to disable the cap for this dataset only, or a positive count.
    """

    name: str
    path: str | None = None
    kaggle_slug: str | None = None
    file_pattern: str = "**/*"
    label_column: str | None = None
    sample_rows: int | None = None
    encoding: str = "utf-8"
    allow_multiple_files: bool = False

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("Every dataset needs a non-empty name")
        if not self.path and not self.kaggle_slug:
            raise ValueError(
                f"Dataset {self.name!r} needs either 'path' or 'kaggle_slug'"
            )
        if self.sample_rows is not None and self.sample_rows != 0 and self.sample_rows < 10:
            raise ValueError(
                f"{self.name}: sample_rows must be >= 10, 0 (no cap), or null (inherit)"
            )
        if not self.encoding.strip():
            raise ValueError(f"{self.name}: encoding must be non-empty")


@dataclass
class DataConfig:
    datasets: list[DatasetConfig]
    common_features: list[str] | None = None
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42
    sample_rows_per_dataset: int | None = 2_000_000
    csv_chunk_rows: int = 100_000
    scaler: str = "fixed_log"
    scaler_fit_rows: int | None = 200_000
    allow_kaggle_download: bool = True
    split_strategy: str = "group_stratified"
    group_columns: list[str] = field(
        default_factory=lambda: ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "PROTOCOL"]
    )
    drop_exact_duplicates: bool = True
    # Drop rows whose model-feature vector *and* label repeat within a domain.
    # NetFlow corpora contain many flows that differ only in endpoints; with
    # endpoint-based grouping those land on both sides of a split.
    drop_feature_duplicates: bool = False
    # Warn when train vs validation/test attack rate differ by more than this.
    split_rate_warning_threshold: float = 0.10
    hash_source_files: bool = True
    strict_protocol: bool = False

    def validate(self) -> None:
        if not 4 <= len(self.datasets) <= 5:
            raise ValueError(
                "The requested protocol needs 4 or 5 datasets; "
                f"configuration contains {len(self.datasets)}"
            )
        names = [d.name for d in self.datasets]
        if len(set(names)) != len(names):
            raise ValueError(f"Dataset names must be unique: {names}")
        for dataset in self.datasets:
            dataset.validate()
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-9:
            raise ValueError("train/validation/test fractions must add to 1")
        if min(self.train_fraction, self.validation_fraction, self.test_fraction) <= 0:
            raise ValueError("All split fractions must be positive")
        if self.csv_chunk_rows < 1_000:
            raise ValueError("csv_chunk_rows must be at least 1000")
        if not 0 < self.split_rate_warning_threshold <= 1:
            raise ValueError("split_rate_warning_threshold must be in (0, 1]")
        if (
            self.sample_rows_per_dataset is not None
            and self.sample_rows_per_dataset < 10
        ):
            raise ValueError("sample_rows_per_dataset must be >= 10 or null")
        if self.common_features is not None:
            normalized = [feature.strip().upper() for feature in self.common_features]
            if not normalized or any(not feature for feature in normalized):
                raise ValueError("common_features must contain non-empty names")
            if len(set(normalized)) != len(normalized):
                raise ValueError("common_features must not contain duplicates")
        if self.scaler not in {
            "fixed_log",
            "quantile",
            "robust",
            "standard",
            "minmax",
            "none",
        }:
            raise ValueError(
                "scaler must be one of: fixed_log, quantile, robust, standard, "
                "minmax, none"
            )
        if self.split_strategy not in {"group_stratified", "row_stratified"}:
            raise ValueError(
                "split_strategy must be 'group_stratified' or 'row_stratified'"
            )
        normalized_groups = [column.strip().upper() for column in self.group_columns]
        if self.split_strategy == "group_stratified" and not normalized_groups:
            raise ValueError("group_stratified splitting needs group_columns")
        if self.strict_protocol:
            if self.common_features is None:
                raise ValueError(
                    "Strict protocol requires a predeclared common_features list"
                )
            if self.scaler != "fixed_log":
                raise ValueError(
                    "Strict protocol requires the stateless fixed_log transform"
                )
            if self.split_strategy != "group_stratified":
                raise ValueError("Strict protocol requires group_stratified splitting")


@dataclass
class ModelConfig:
    architectures: list[str] = field(default_factory=lambda: ["mlp", "numerical_feature_transformer"])
    latent_dim: int = 32
    mlp_hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    dropout: float = 0.10
    nft_d_token: int = 16
    nft_heads: int = 4
    nft_layers: int = 2
    nft_ffn_factor: int = 4

    def validate(self) -> None:
        allowed = {"mlp", "numerical_feature_transformer"}
        if not self.architectures or set(self.architectures) - allowed:
            raise ValueError(f"architectures must be a non-empty subset of {allowed}")
        if self.latent_dim < 2 or any(width < 2 for width in self.mlp_hidden_dims):
            raise ValueError("latent and hidden dimensions must be >= 2")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.nft_d_token < 1 or self.nft_heads < 1 or self.nft_ffn_factor < 1:
            raise ValueError(
                "Numerical-Feature Transformer token/head/FFN dimensions must be positive"
            )
        if self.nft_d_token % self.nft_heads:
            raise ValueError("nft_d_token must be divisible by nft_heads")
        if self.nft_layers < 1:
            raise ValueError("nft_layers must be >= 1")


@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 1e-3
    optimizer: str = "sgd"
    sgd_momentum: float = 0.0
    weight_decay: float = 0.0
    patience: int = 5
    min_delta: float = 1e-4
    fixed_class_weights: list[float] = field(default_factory=lambda: [1.0, 1.0])
    gradient_clip_norm: float = 5.0
    domain_sampling: str = "proportional"
    checkpoint_selection: str = "final"
    seeds: list[int] = field(default_factory=lambda: [42, 1337, 2026])
    strict_unlearning_protocol: bool = False

    def validate(self) -> None:
        if min(self.epochs, self.batch_size, self.patience) < 1:
            raise ValueError("epochs, batch_size, and patience must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer hyperparameters")
        if self.optimizer not in {"sgd", "adamw"}:
            raise ValueError("optimizer must be 'sgd' or 'adamw'")
        if not 0 <= self.sgd_momentum < 1:
            raise ValueError("sgd_momentum must be in [0, 1)")
        if self.min_delta < 0:
            raise ValueError("min_delta must be non-negative")
        if len(self.fixed_class_weights) != 2 or any(
            value <= 0 for value in self.fixed_class_weights
        ):
            raise ValueError("fixed_class_weights must contain two positive values")
        if self.gradient_clip_norm < 0:
            raise ValueError("gradient_clip_norm must be non-negative")
        if self.domain_sampling not in {"proportional", "balanced"}:
            raise ValueError("domain_sampling must be 'proportional' or 'balanced'")
        if self.checkpoint_selection not in {"final", "early_stopping"}:
            raise ValueError("checkpoint_selection must be 'final' or 'early_stopping'")
        if not self.seeds:
            raise ValueError("At least one seed is required")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Training seeds must be unique")
        if self.strict_unlearning_protocol:
            if self.optimizer != "sgd":
                raise ValueError("Strict unlearning requires optimizer='sgd'")
            if self.sgd_momentum != 0 or self.weight_decay != 0:
                raise ValueError(
                    "Strict unlearning requires zero momentum and weight decay"
                )
            if self.domain_sampling != "proportional":
                raise ValueError(
                    "Strict unlearning requires proportional domain sampling"
                )
            if self.checkpoint_selection != "final":
                raise ValueError("Strict unlearning requires a fixed final checkpoint")


@dataclass
class UnlearningConfig:
    """Published baselines plus the explicitly proposed DC-SSD method."""

    methods: list[str] = field(
        default_factory=lambda: [
            "rollback_repair",
            "retain_finetune",
            "ssd_canonical",
            "dc_ssd_no_contrast",
            "dc_ssd_no_class_balance",
            "dc_ssd",
            "scrub_r",
            "retain_finetune_timed",
        ]
    )

    # Earlier amnesiac baseline; retained because its failure is informative.
    rollback_scale: float = 1.0
    repair_epochs: int = 2
    repair_fraction: float = 0.25
    repair_learning_rate: float = 2e-3

    # Simplest possible alternative: plain supervised fine-tuning on the
    # retain set, no forget access at all. Every more sophisticated method
    # above must earn its complexity against this baseline. The separate
    # method ``retain_finetune_timed`` ignores the epoch count and trains for
    # as long as SCRUB+R took on the same deletion.
    retain_finetune_epochs: int = 2
    retain_finetune_fraction: float = 1.0
    retain_finetune_learning_rate: float = 1e-3

    # Fisher estimator shared by canonical SSD and DC-SSD.
    fisher_batch_size: int = 64
    fisher_epsilon: float = 1e-12

    # Published CIFAR/ResNet setting, not a universal AAAI 2024 default. With a 25% deletion,
    # alpha=10 can select zero weights; the notebook reports that honestly.
    ssd_alpha: float = 10.0
    ssd_lambda: float = 1.0
    # Every value here becomes its own reported baseline row
    # (``ssd_canonical@alpha=2``), so the paper default is never the only
    # canonical SSD result. Values equal to ``ssd_alpha`` are not repeated.
    ssd_alpha_sweep: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 5.0])

    # Proposed class-balanced, equal-domain DC-SSD starting point.
    dc_ssd_alpha: float = 2.0
    dc_ssd_lambda: float = 1.0
    dc_ssd_reference: str = "mean"

    # SCRUB+R settings closest to the paper's ResNet/CIFAR class protocol.
    scrub_steps: int = 3
    scrub_max_steps: int = 2
    scrub_forget_batch_size: int = 32
    scrub_retain_batch_size: int = 128
    scrub_optimizer: str = "sgd"
    scrub_learning_rate: float = 5e-4
    # Extra learning rates are kept close to the published 5e-4 value.  The
    # earlier 5e-3/1e-2 sweep can make full-domain KL maximization overflow
    # after thousands of NetFlow batches and is therefore not used.
    scrub_learning_rate_sweep: list[float] = field(
        default_factory=lambda: [1e-4, 1e-3]
    )
    scrub_momentum: float = 0.9
    scrub_weight_decay: float = 5e-4
    # Numerical-stability adaptation for much larger whole-domain forget sets.
    # The original SCRUB notebook defines clip=0.2, although its public training
    # loop leaves clipping commented out; we apply norm clipping explicitly here.
    scrub_gradient_clip_norm: float = 0.2
    scrub_temperature: float = 4.0
    scrub_alpha: float = 0.001
    scrub_gamma: float = 0.99
    # Milestones are counted in SCRUB outer steps; a milestone >= scrub_steps
    # fires after the last update and is therefore rejected by validate().
    scrub_lr_milestones: list[int] = field(default_factory=lambda: [2])
    scrub_lr_decay_factor: float = 0.1

    def validate(self) -> None:
        allowed = {
            "rollback_repair",
            "retain_finetune",
            "ssd_canonical",
            "dc_ssd_no_contrast",
            "dc_ssd_no_class_balance",
            "dc_ssd",
            "scrub_r",
            "retain_finetune_timed",
        }
        if not self.methods:
            raise ValueError("At least one unlearning method must be enabled")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("Unlearning methods must not contain duplicates")
        unknown = set(self.methods) - allowed
        if unknown:
            raise ValueError(f"Unknown unlearning methods: {sorted(unknown)}")
        if "retain_finetune_timed" in self.methods and "scrub_r" not in self.methods:
            raise ValueError(
                "retain_finetune_timed copies the running time of scrub_r; enable both"
            )
        if self.rollback_scale < 0:
            raise ValueError("rollback_scale must be non-negative")
        if self.repair_epochs < 0:
            raise ValueError("repair_epochs must be >= 0")
        if not 0 < self.repair_fraction <= 1:
            raise ValueError("repair_fraction must be in (0, 1]")
        if self.repair_learning_rate <= 0:
            raise ValueError("repair_learning_rate must be positive")
        if self.retain_finetune_epochs < 0:
            raise ValueError("retain_finetune_epochs must be >= 0")
        if not 0 < self.retain_finetune_fraction <= 1:
            raise ValueError("retain_finetune_fraction must be in (0, 1]")
        if self.retain_finetune_learning_rate <= 0:
            raise ValueError("retain_finetune_learning_rate must be positive")
        if self.fisher_batch_size < 1 or self.fisher_epsilon <= 0:
            raise ValueError("Fisher batch size and epsilon must be positive")
        if min(
            self.ssd_alpha,
            self.ssd_lambda,
            self.dc_ssd_alpha,
            self.dc_ssd_lambda,
        ) <= 0:
            raise ValueError("SSD alpha/lambda parameters must be positive")
        if any(alpha <= 0 for alpha in self.ssd_alpha_sweep):
            raise ValueError("ssd_alpha_sweep values must be positive")
        if len(set(self.ssd_alpha_sweep)) != len(self.ssd_alpha_sweep):
            raise ValueError("ssd_alpha_sweep must not contain duplicates")
        if any(rate <= 0 for rate in self.scrub_learning_rate_sweep):
            raise ValueError("scrub_learning_rate_sweep values must be positive")
        if len(set(self.scrub_learning_rate_sweep)) != len(
            self.scrub_learning_rate_sweep
        ):
            raise ValueError("scrub_learning_rate_sweep must not contain duplicates")
        if self.dc_ssd_reference not in {"mean", "max"}:
            raise ValueError("dc_ssd_reference must be 'mean' or 'max'")
        if self.scrub_steps < 1:
            raise ValueError("scrub_steps must be positive")
        if not 0 <= self.scrub_max_steps <= self.scrub_steps:
            raise ValueError("scrub_max_steps must be between 0 and scrub_steps")
        if min(
            self.scrub_forget_batch_size,
            self.scrub_retain_batch_size,
        ) < 1:
            raise ValueError("SCRUB batch sizes must be positive")
        if self.scrub_optimizer not in {"sgd", "adam"}:
            raise ValueError("scrub_optimizer must be 'sgd' or 'adam'")
        if self.scrub_learning_rate <= 0 or self.scrub_weight_decay < 0:
            raise ValueError("Invalid SCRUB optimizer parameters")
        if self.scrub_gradient_clip_norm <= 0:
            raise ValueError("scrub_gradient_clip_norm must be positive")
        if not 0 <= self.scrub_momentum < 1:
            raise ValueError("scrub_momentum must be in [0, 1)")
        if self.scrub_temperature <= 0:
            raise ValueError("scrub_temperature must be positive")
        if min(self.scrub_alpha, self.scrub_gamma) < 0:
            raise ValueError("SCRUB loss weights must be non-negative")
        if self.scrub_alpha + self.scrub_gamma <= 0:
            raise ValueError("At least one SCRUB retain loss must be active")
        if (
            any(step < 1 for step in self.scrub_lr_milestones)
            or sorted(set(self.scrub_lr_milestones)) != self.scrub_lr_milestones
        ):
            raise ValueError("SCRUB LR milestones must be sorted unique positives")
        if any(step >= self.scrub_steps for step in self.scrub_lr_milestones):
            raise ValueError(
                "SCRUB LR milestones must be < scrub_steps; a milestone at or "
                "after the final step never affects an update"
            )
        if not 0 < self.scrub_lr_decay_factor <= 1:
            raise ValueError("scrub_lr_decay_factor must be in (0, 1]")

    def expanded_methods(self) -> list[tuple[str, str, dict[str, float]]]:
        """Return (label, base_method, overrides) including sweep variants.

        Time-matched fine-tuning always comes last: it needs SCRUB+R's time.
        """

        expanded: list[tuple[str, str, dict[str, float]]] = []
        ordered = sorted(self.methods, key=lambda name: name == "retain_finetune_timed")
        for method in ordered:
            expanded.append((method, method, {}))
            if method == "ssd_canonical":
                for alpha in self.ssd_alpha_sweep:
                    if alpha != self.ssd_alpha:
                        expanded.append(
                            (f"ssd_canonical@alpha={alpha:g}", method, {"alpha": alpha})
                        )
            elif method == "scrub_r":
                for rate in self.scrub_learning_rate_sweep:
                    if rate != self.scrub_learning_rate:
                        expanded.append(
                            (f"scrub_r@lr={rate:g}", method, {"learning_rate": rate})
                        )
        labels = [label for label, _, _ in expanded]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Expanded method labels collide: {labels}")
        return expanded

@dataclass
class AttackConfig:
    max_samples_per_class: int = 10_000
    fixed_fpr: float = 0.01
    bootstrap_repetitions: int = 1_000
    confidence_level: float = 0.95

    def validate(self) -> None:
        if self.max_samples_per_class < 10:
            raise ValueError("max_samples_per_class must be >= 10")
        if not 0 < self.fixed_fpr < 1:
            raise ValueError("fixed_fpr must be in (0, 1)")
        if self.bootstrap_repetitions < 0:
            raise ValueError("bootstrap_repetitions must be >= 0")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be in (0, 1)")


@dataclass
class RuntimeConfig:
    output_dir: str = "artifacts/netflow_unlearning"
    device: str = "auto"
    num_workers: int = 0
    save_predictions: bool = False
    deterministic: bool = True

    def validate(self) -> None:
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")


@dataclass
class ExperimentConfig:
    data: DataConfig
    models: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    unlearning: UnlearningConfig = field(default_factory=UnlearningConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self) -> None:
        self.data.validate()
        self.models.validate()
        self.training.validate()
        self.unlearning.validate()
        self.attack.validate()
        self.runtime.validate()
        if self.data.strict_protocol != self.training.strict_unlearning_protocol:
            raise ValueError(
                "data.strict_protocol and training.strict_unlearning_protocol "
                "must agree"
            )
        if self.data.strict_protocol and len(self.training.seeds) < 3:
            raise ValueError(
                "Publication protocol requires at least three independent seeds"
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        data_raw = dict(raw["data"])
        data_raw["datasets"] = [DatasetConfig(**d) for d in data_raw["datasets"]]
        config = cls(
            data=DataConfig(**data_raw),
            models=ModelConfig(**raw.get("models", {})),
            training=TrainingConfig(**raw.get("training", {})),
            unlearning=UnlearningConfig(**raw.get("unlearning", {})),
            attack=AttackConfig(**raw.get("attack", {})),
            runtime=RuntimeConfig(**raw.get("runtime", {})),
        )
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        config_path = Path(path).expanduser().resolve()
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        config = cls.from_dict(raw)

        # Dataset paths in a checked-in config are relative to that config.
        for dataset in config.data.datasets:
            if dataset.path and not Path(dataset.path).expanduser().is_absolute():
                dataset.path = str((config_path.parent / dataset.path).resolve())
        output = Path(config.runtime.output_dir).expanduser()
        if not output.is_absolute():
            config.runtime.output_dir = str((config_path.parent / output).resolve())
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
