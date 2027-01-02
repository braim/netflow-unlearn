"""Ready-made experiment configurations: ``smoke``, ``quick`` and ``full``.

This replaces the notebook's "Edit the run here" cell. ``smoke`` generates tiny
synthetic files; ``quick`` uses the real datasets with a 10,000-row cap, two
training epochs, one seed and shortened schedules; ``full`` applies the strict
comparison configuration with a uniform per-dataset row cap and three seeds.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from .config import (
    PUBLIC_V3_MODEL_FEATURES,
    AttackConfig,
    DataConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    TrainingConfig,
    UnlearningConfig,
)
from .synthetic import make_synthetic_config

MODES = ("smoke", "quick", "full")

DEFAULT_METHODS = [
    "rollback_repair",
    "retain_finetune",
    "ssd_canonical",
    "dc_ssd_no_contrast",
    "dc_ssd_no_class_balance",
    "dc_ssd",
    "scrub_r",
    "retain_finetune_timed",
]
DEFAULT_SEEDS = [42, 1337, 2026]  # full mode requires at least three seeds
DEFAULT_SAMPLE_ROWS_PER_DATASET = 2_000_000  # fixed uniform cap, not "all rows"
DEFAULT_SSD_ALPHA_SWEEP = [1.0, 2.0, 3.0, 5.0]  # each its own canonical-SSD row
DEFAULT_SCRUB_LR_SWEEP = [1e-4, 1e-3]  # stable sweep around the published 5e-4
DEFAULT_OUTPUT_DIR = "artifacts/netflow_unlearning"

# Optional stages that extend a finished run, cheapest first. The first two only
# measure saved models, so they run by default; the others are opt-in.
EXTRAS = (
    "false-alarms", "retrain-noise", "sum-detector", "separate-models", "sisa", "weight-tests",
    "random-deletion",
)
DEFAULT_EXTRAS = EXTRAS[:2]

# "paper" reproduces the published 8.8k-17.0k-parameter models exactly.
# "large" (0.78M and 1.24M parameters) checks that the findings do not depend on
# such small models. It is not expected to make retraining expensive here.
MODEL_SCALES: dict[str, dict[str, object]] = {
    "paper": {
        "latent_dim": 32,
        "mlp_hidden_dims": [128, 64],
        "dropout": 0.10,
        "nft_d_token": 16,
        "nft_heads": 4,
        "nft_layers": 2,
        "nft_ffn_factor": 4,
    },
    "large": {
        "latent_dim": 256,
        "mlp_hidden_dims": [1024, 512, 256],
        "dropout": 0.10,
        "nft_d_token": 128,
        "nft_heads": 8,
        "nft_layers": 6,
        "nft_ffn_factor": 4,
    },
}

# (name, file_pattern inside data_dir, Kaggle slug)
REAL_DATASETS = [
    ("NF-UNSW-NB15", "**/*UNSW*N*15*v3*", "seyhed/nf-unsw-nb15-v3"),
    ("NF-ToN-IoT", "**/*ToN*IoT*v3*", "seyhed/nf-ton-iot-v3"),
    ("NF-BoT-IoT", "**/*BoT*IoT*v3*", "seyhed/nf-bot-iot-v3"),
    ("NF-CSE-CIC-IDS2018", "**/*CIC*IDS2018*v3*", "seyhed/nf-cicids2018-v3"),
]


def make_real_config(
    data_dir: str | Path = "datasets",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    allow_kaggle_download: bool = True,
    sample_rows_per_dataset: int | None = DEFAULT_SAMPLE_ROWS_PER_DATASET,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    drop_feature_duplicates: bool = True,
    ssd_alpha_sweep: Sequence[float] = DEFAULT_SSD_ALPHA_SWEEP,
    scrub_lr_sweep: Sequence[float] = DEFAULT_SCRUB_LR_SWEEP,
    methods: Sequence[str] = DEFAULT_METHODS,
    device: str = "auto",
    save_predictions: bool = False,
    csv_encoding: str = "utf-8",
    model_scale: str = "paper",
) -> ExperimentConfig:
    """Strict ("full") configuration for the four NF-v3 datasets."""

    if model_scale not in MODEL_SCALES:
        raise ValueError(f"model_scale must be one of {sorted(MODEL_SCALES)}, got {model_scale!r}")
    data_dir = Path(data_dir).expanduser().resolve()
    datasets = [
        DatasetConfig(
            name=name,
            path=str(data_dir),
            file_pattern=pattern,
            kaggle_slug=slug,
            encoding=csv_encoding,
            allow_multiple_files=False,
        )
        for name, pattern, slug in REAL_DATASETS
    ]
    return ExperimentConfig(
        data=DataConfig(
            datasets=datasets,
            common_features=PUBLIC_V3_MODEL_FEATURES.copy(),
            train_fraction=0.70,
            validation_fraction=0.15,
            test_fraction=0.15,
            seed=42,
            sample_rows_per_dataset=sample_rows_per_dataset,
            csv_chunk_rows=100_000,
            scaler="fixed_log",
            scaler_fit_rows=None,
            allow_kaggle_download=allow_kaggle_download,
            split_strategy="group_stratified",
            group_columns=["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "PROTOCOL"],
            drop_exact_duplicates=True,
            drop_feature_duplicates=drop_feature_duplicates,
            hash_source_files=True,
            strict_protocol=True,
        ),
        models=ModelConfig(
            architectures=["mlp", "numerical_feature_transformer"],
            **MODEL_SCALES[model_scale],
        ),
        training=TrainingConfig(
            epochs=20,
            batch_size=256,
            learning_rate=1e-2,
            optimizer="sgd",
            sgd_momentum=0.0,
            weight_decay=0.0,
            patience=5,
            min_delta=1e-4,
            fixed_class_weights=[1.0, 1.0],
            gradient_clip_norm=5.0,
            domain_sampling="proportional",
            checkpoint_selection="final",
            seeds=list(seeds),
            strict_unlearning_protocol=True,
        ),
        unlearning=UnlearningConfig(
            methods=list(methods),
            rollback_scale=1.0,
            repair_epochs=2,
            repair_fraction=0.25,
            repair_learning_rate=2e-3,
            fisher_batch_size=64,  # SSD authors' full-class loader default
            ssd_alpha=10.0,
            ssd_lambda=1.0,
            ssd_alpha_sweep=list(ssd_alpha_sweep),
            dc_ssd_alpha=2.0,
            dc_ssd_lambda=1.0,
            dc_ssd_reference="mean",
            scrub_steps=3,
            scrub_max_steps=2,
            scrub_forget_batch_size=32,  # SCRUB large-scale delete batch
            scrub_retain_batch_size=128,
            scrub_optimizer="sgd",
            scrub_learning_rate=5e-4,
            scrub_learning_rate_sweep=list(scrub_lr_sweep),
            scrub_momentum=0.9,
            scrub_weight_decay=5e-4,
            scrub_temperature=4.0,
            scrub_alpha=0.001,
            scrub_gamma=0.99,
            scrub_lr_milestones=[2],
            scrub_lr_decay_factor=0.1,
        ),
        attack=AttackConfig(
            max_samples_per_class=10_000,
            fixed_fpr=0.01,
            bootstrap_repetitions=1_000,
            confidence_level=0.95,
        ),
        runtime=RuntimeConfig(
            output_dir=str(Path(output_dir).expanduser().resolve()),
            device=device,
            save_predictions=save_predictions,
            deterministic=True,
        ),
    )


def apply_quick_mode(config: ExperimentConfig) -> ExperimentConfig:
    """Shrink a real-data config to the notebook's ``quick`` settings in place."""

    config.data.sample_rows_per_dataset = 10_000
    config.data.hash_source_files = False
    config.data.strict_protocol = False
    config.training.epochs = 2
    config.training.seeds = config.training.seeds[:1]
    config.training.strict_unlearning_protocol = False
    config.unlearning.repair_epochs = 1
    config.unlearning.fisher_batch_size = 512
    config.unlearning.scrub_steps = 2
    config.unlearning.scrub_max_steps = 1
    config.unlearning.scrub_forget_batch_size = 256
    config.unlearning.scrub_retain_batch_size = 256
    config.unlearning.scrub_lr_milestones = [1]
    config.unlearning.ssd_alpha_sweep = [2.0]
    config.unlearning.scrub_learning_rate_sweep = [1e-3]
    config.attack.max_samples_per_class = 1_000
    config.attack.bootstrap_repetitions = 50
    return config


def make_config(
    mode: str,
    *,
    smoke_root: str | Path | None = None,
    methods: Sequence[str] | None = None,
    **real_kwargs,
) -> ExperimentConfig:
    """Build and validate the configuration for ``mode``."""

    if mode == "smoke":
        root = Path(smoke_root) if smoke_root else Path(
            tempfile.mkdtemp(prefix="netflow_unlearning_smoke_")
        )
        output_dir = real_kwargs.get("output_dir")
        config = make_synthetic_config(root, output_dir=output_dir)
        if "device" in real_kwargs:
            config.runtime.device = real_kwargs["device"]
    elif mode in {"quick", "full"}:
        config = make_real_config(**real_kwargs)
        if mode == "quick":
            apply_quick_mode(config)
    else:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    if methods is not None:
        config.unlearning.methods = list(methods)
    config.validate()
    return config


def model_size(config: ExperimentConfig) -> str:
    """Name of the preset that the model sizes match, or ``custom``."""

    for name, sizes in MODEL_SCALES.items():
        if all(getattr(config.models, key) == value for key, value in sizes.items()):
            return name
    return "custom"


def left_out(
    config: ExperimentConfig, extras: Sequence[str], sequential: bool
) -> list[str]:
    """What a run could include but does not, and how to add it.

    Printed before every run, so that nothing is taken for done by mistake.
    """

    size = model_size(config)
    missing = [f"{name} models (--model-scale {name})" for name in MODEL_SCALES if name != size]
    missing += [f"{name} (--extras {name})" for name in EXTRAS if name not in extras]
    if "random-deletion" in extras:
        missing.append(
            "the conversation control of random-deletion (afterwards: netflow-unlearn "
            "extras RUN random-deletion --controls random class-matched conversations)"
        )
    if not sequential:
        missing.append("departures in a row (--sequential)")
    methods = [name for name in DEFAULT_METHODS if name not in config.unlearning.methods]
    if methods:
        missing.append(f"these methods: {', '.join(methods)}")
    return missing


def describe(config: ExperimentConfig, mode: str | None = None) -> str:
    lines = []
    if mode:
        lines.append(f"Mode: {mode}")
    lines += [
        f"Model size: {model_size(config)} (MLP layers {config.models.mlp_hidden_dims}, "
        f"Transformer {config.models.nft_layers} layers of width {config.models.nft_d_token})",
        f"Architectures: {config.models.architectures}",
        f"Datasets: {[dataset.name for dataset in config.data.datasets]}",
        f"Methods: {config.unlearning.methods}",
        f"Per-dataset row cap: {config.data.sample_rows_per_dataset}",
        f"Seeds: {config.training.seeds}",
        f"Device request: {config.runtime.device}",
        f"Output dir: {config.runtime.output_dir}",
        "Strict protocol checks (not scientific certification): "
        f"{config.data.strict_protocol}",
    ]
    return "\n".join(lines)
