"""One finished tiny run, shared by the tests of all optional stages."""

import gc
import hashlib

import pytest
import scipy.stats  # noqa: F401  (imported early so that it is frozen below)
import sklearn.linear_model  # noqa: F401
import sklearn.metrics  # noqa: F401

import netflow_unlearning.experiment
from netflow_unlearning import make_config, sum_detector

# A run collects garbage hundreds of times. Leaving out the libraries loaded so
# far makes the tests about four times faster and changes no result.
gc.freeze()


@pytest.fixture(scope="session", autouse=True)
def small_sum_detector():
    """Few random units are enough to test the code of that stage."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sum_detector, "UNITS", 96)
        patch.setattr(sum_detector, "SIZES", (48, 96, 160))
        yield


@pytest.fixture(scope="session")
def finished(tmp_path_factory):
    """Two seeds of the smoke preset. Stages may add folders but change nothing."""

    root = tmp_path_factory.mktemp("finished")
    config = make_config("smoke", smoke_root=root / "data", device="cpu")
    config.training.seeds = [42, 7]
    config.attack.bootstrap_repetitions = 2  # no test here reads the intervals
    return netflow_unlearning.experiment.run_experiment(config, run_dir=root / "run")


@pytest.fixture(scope="session")
def main_files(finished):
    """Function returning a checksum of every file that belongs to the main run."""

    names = [path for path in finished.rglob("*") if path.is_file()]

    def checksums():
        return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in names}

    return checksums
