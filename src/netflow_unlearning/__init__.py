"""Leave-one-domain-out machine unlearning for NetFlow intrusion detection.

Compares an untouched original model, retained-only retraining, amnesiac
rollback, canonical SSD, SCRUB+R and the proposed class-balanced
Domain-Contrastive SSD (DC-SSD) on MLP and numerical-feature Transformer
classifiers.
"""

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
from .presets import make_config, make_real_config
from .synthetic import make_synthetic_config

__version__ = "0.1.0"


def run_experiment(*args, **kwargs):
    """Lazy wrapper around :func:`netflow_unlearning.experiment.run_experiment`."""
    from .experiment import run_experiment as _run

    return _run(*args, **kwargs)


__all__ = [
    "PUBLIC_V3_MODEL_FEATURES",
    "AttackConfig",
    "DataConfig",
    "DatasetConfig",
    "ExperimentConfig",
    "ModelConfig",
    "RuntimeConfig",
    "TrainingConfig",
    "UnlearningConfig",
    "make_config",
    "make_real_config",
    "make_synthetic_config",
    "run_experiment",
]
