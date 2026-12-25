"""End-to-end smoke test on tiny synthetic domains (implementation check only)."""

import pandas as pd
import pytest

from netflow_unlearning import make_config
from netflow_unlearning.cli import main


def test_configs_validate(tmp_path):
    make_config("smoke", smoke_root=tmp_path)
    make_config("quick", data_dir=tmp_path, output_dir=tmp_path / "out")
    make_config("full", data_dir=tmp_path, output_dir=tmp_path / "out")


@pytest.mark.slow
def test_smoke_run(tmp_path):
    run_dir = tmp_path / "run"
    assert main([
        "run", "--mode", "smoke", "--device", "cpu",
        "--smoke-root", str(tmp_path / "data"), "--run-dir", str(run_dir),
    ]) == 0
    summary = pd.read_csv(run_dir / "summary.csv")
    assert len(summary) > 0
    assert "retain_finetune_timed" in set(summary["method"])
    assert (run_dir / "false_alarms" / "summary_aggregated.csv").exists()  # on by default
    assert not (run_dir / "random_deletion").exists()  # off by default
    assert main(["report", str(run_dir)]) == 0
