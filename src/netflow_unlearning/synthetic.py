"""Tiny synthetic NetFlow domains for an end-to-end smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    AttackConfig,
    DataConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    TrainingConfig,
    UnlearningConfig,
)


def make_synthetic_config(
    root: str | Path, output_dir: str | Path | None = None
) -> ExperimentConfig:
    """Write four tiny NetFlow-like CSV domains under ``root`` and return a smoke config.

    The synthetic label is a deterministic function of ``PROTOCOL``; this checks
    execution and label handling only, never unlearning effectiveness.
    """
    root = Path(root).resolve()
    data_dir = root / "synthetic_domains"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    specs = []
    names = ["NF-SYNTH-A", "NF-SYNTH-B", "NF-SYNTH-C", "NF-SYNTH-D"]
    for domain_index, name in enumerate(names):
        rows = 320
        protocol = rng.integers(0, 4, size=rows)
        packets = rng.poisson(12 + domain_index, size=rows) + 1
        in_bytes = packets * rng.lognormal(4.0 + 0.08 * domain_index, 0.5, rows)
        out_bytes = packets * rng.lognormal(3.6 - 0.04 * domain_index, 0.6, rows)
        duration = rng.lognormal(4.0 + 0.1 * domain_index, 0.7, rows)
        # A deliberately simple, balanced task makes smoke-test utility
        # nonzero for both architectures; these scores are not research results.
        labels = (protocol >= 2).astype(np.int64)
        frame = pd.DataFrame(
            {
                "IPV4_SRC_ADDR": [
                    f"10.{domain_index}.0.{i % 255}" for i in range(rows)
                ],
                "IPV4_DST_ADDR": [
                    f"172.16.{domain_index}.{i % 255}" for i in range(rows)
                ],
                "L4_SRC_PORT": rng.integers(1_024, 65_535, rows),
                "L4_DST_PORT": rng.integers(1, 65_535, rows),
                "PROTOCOL": protocol,
                "IN_BYTES": in_bytes,
                "IN_PKTS": packets,
                "OUT_BYTES": out_bytes,
                "OUT_PKTS": rng.poisson(9, size=rows) + 1,
                "TCP_FLAGS": rng.integers(0, 32, rows),
                "FLOW_DURATION_MILLISECONDS": duration,
                "SRC_TO_DST_IAT_MAX": rng.lognormal(2.0, 0.8, rows),
                "DST_TO_SRC_IAT_MAX": rng.lognormal(1.8, 0.9, rows),
                f"DOMAIN_ONLY_{domain_index}": rng.normal(size=rows),
            }
        )
        if domain_index == 0:
            frame["Label"] = labels
        elif domain_index == 1:
            frame["LABEL"] = np.where(labels == 1, "Attack", "Benign")
        elif domain_index == 2:
            frame["label"] = labels.astype(bool)
        else:
            frame["Label"] = np.where(labels == 1, "DDoS", "Normal")
        if domain_index < 3:  # the last domain has no attack names on purpose
            names_by_protocol = np.array(["Benign", "Benign", "DoS", "Scanning"])
            frame["Attack"] = names_by_protocol[protocol]
        path = data_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        specs.append(DatasetConfig(name=name, path=str(path), sample_rows=None))

    return ExperimentConfig(
        data=DataConfig(
            datasets=specs,
            common_features=[
                "PROTOCOL",
                "IN_BYTES",
                "IN_PKTS",
                "OUT_BYTES",
                "OUT_PKTS",
                "TCP_FLAGS",
                "FLOW_DURATION",
                "SRC_TO_DST_IAT_MAX",
                "DST_TO_SRC_IAT_MAX",
                "BYTES_PER_PKT",
            ],
            sample_rows_per_dataset=None,
            csv_chunk_rows=1_000,
            scaler="fixed_log",
            scaler_fit_rows=None,
            allow_kaggle_download=False,
            split_strategy="group_stratified",
            hash_source_files=False,
            drop_feature_duplicates=True,
            strict_protocol=False,
        ),
        models=ModelConfig(
            architectures=["mlp", "numerical_feature_transformer"],
            latent_dim=8,
            mlp_hidden_dims=[16],
            dropout=0.0,
            nft_d_token=8,
            nft_heads=2,
            nft_layers=1,
            nft_ffn_factor=2,
        ),
        training=TrainingConfig(
            epochs=8,
            batch_size=64,
            learning_rate=2e-2,
            patience=2,
            seeds=[42],
            strict_unlearning_protocol=False,
        ),
        unlearning=UnlearningConfig(
            repair_epochs=1,
            repair_fraction=0.25,
            repair_learning_rate=5e-4,
            fisher_batch_size=64,
            scrub_steps=2,
            scrub_max_steps=1,
            scrub_forget_batch_size=64,
            scrub_retain_batch_size=64,
            scrub_lr_milestones=[1],
            ssd_alpha_sweep=[2.0],
            scrub_learning_rate_sweep=[1e-3],
        ),
        attack=AttackConfig(
            max_samples_per_class=30,
            fixed_fpr=0.05,
            bootstrap_repetitions=25,
        ),
        runtime=RuntimeConfig(
            output_dir=str(
                Path(output_dir or root / "results").expanduser().resolve()
            ),
            device="cpu",
            deterministic=True,
        ),
    )
