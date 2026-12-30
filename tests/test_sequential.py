"""Sequential-deletion stage: protocol invariants on tiny synthetic domains."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from netflow_unlearning import make_config, sequential, unlearning
from netflow_unlearning.cli import main
from netflow_unlearning.separate_models import own_model
from netflow_unlearning.stage import FinishedRun

KEYS = ["architecture", "seed", "order", "method", "step"]


@pytest.mark.parametrize("count", [4, 5])
def test_orders_are_balanced(count):
    names = [str(index) for index in range(count)]
    orders = sequential.deletion_orders(names)
    repeats = len(orders) // count
    for position in range(count):
        assert sorted(order[position] for order in orders) == sorted(names * repeats)
    pairs = [pair for order in orders for pair in zip(order, order[1:])]
    assert {pairs.count(pair) for pair in pairs} == {repeats}
    assert len(set(pairs)) == count * (count - 1)


def test_plan_is_validated_before_running(tmp_path):
    config = make_config("full", data_dir=tmp_path, output_dir=tmp_path)
    plan = sequential.make_plan(config)
    assert plan["depth"] == 3 and plan["multi_domain_retrainings_per_model"] == 8
    assert "ssd_canonical@alpha=2" in plan["methods"] and len(plan["methods"]) == 8
    assert len(sequential.make_plan(config, sweeps=True)["methods"]) == 13
    for bad in (1, 4):
        with pytest.raises(ValueError):
            sequential.make_plan(config, depth=bad)
    with pytest.raises(ValueError):
        sequential.make_plan(config, methods=["typo"])


@pytest.fixture(scope="module")
def sequence(finished, main_files):
    before = main_files()
    assert main(["sequence", str(finished), "--sweeps"]) == 0
    assert main_files() == before, "the stage modified files of the main run"
    return finished


def _table(run_dir, name):
    return pd.read_csv(run_dir / "sequential" / f"{name}.csv", float_precision="round_trip")


@pytest.mark.slow
@pytest.mark.parametrize("architecture", ["mlp", "numerical_feature_transformer"])
def test_separate_models_can_read_the_single_network_models(sequence, tmp_path, architecture):
    """They are saved here and equal the ones that the other stage would train."""

    run = FinishedRun.open(sequence, "cpu")
    name = list(run.domains)[2]
    read, cost = own_model(run, architecture, 42, name, tmp_path)
    assert cost["source"] == "sequential stage" and cost["training_seconds"] > 0
    trained, _ = own_model(run, architecture, 42, name, tmp_path, reuse=False)
    assert all(torch.equal(value, trained[key]) for key, value in read.items())


@pytest.mark.slow
def test_first_step_reproduces_the_main_experiment(sequence):
    steps = _table(sequence, "step_metrics")
    first = steps[steps["step"] == 1]
    main_run = pd.read_csv(sequence / "summary.csv", float_precision="round_trip")
    main_run = main_run[main_run["method"] != "retain_finetune_timed"]
    joined = first.merge(
        main_run, left_on=["architecture", "seed", "deleted_now", "method"],
        right_on=["architecture", "seed", "forgotten_domain", "method"],
    )
    assert len(joined) == len(main_run)
    for mine, theirs in {
        "retained_macro_f1": "method_retained_macro_f1",
        "deleted_macro_f1": "method_forgotten_f1",
        "retrained_retained_macro_f1": "retrained_retained_macro_f1_y",
        "worst_abs_mia_auc_gap": "method_abs_mia_auc_gap_from_retrained",
    }.items():
        mine = mine if mine in joined else f"{mine}_x"
        np.testing.assert_allclose(joined[mine], joined[theirs], atol=1e-12, err_msg=mine)


@pytest.mark.slow
def test_controls_and_accounting(sequence):
    steps = _table(sequence, "step_metrics")
    assert (steps["status"] == "ok").all()
    assert not steps.duplicated(KEYS).any()
    gold = steps[steps["method"] == "retrained"]
    assert (gold[["retained_f1_gap", "deleted_f1_gap", "worst_abs_mia_auc_gap"]] == 0).all(axis=None)
    np.testing.assert_allclose(
        gold["cumulative_seconds"], gold["cumulative_retraining_seconds"]
    )
    for _, group in steps.groupby(KEYS[:-1]):
        np.testing.assert_allclose(
            group["request_seconds"].cumsum(), group["cumulative_seconds"]
        )
    fisher = steps["method"].str.contains("ssd")
    assert (steps.loc[fisher, "fisher_refresh_seconds"] > 0).all()
    assert (steps.loc[~fisher, "fisher_refresh_seconds"] == 0).all()
    reversal = _table(sequence, "forgetting_reversal")
    assert (reversal[reversal["method"] == "retrained"]["f1_reversal"] == 0).all()
    assert (reversal[reversal["method"] == "original"]["mia_auc_change"] == 0).all()


@pytest.mark.slow
def test_completed_stage_is_not_overwritten_and_report_works(sequence):
    with pytest.raises(FileExistsError):
        sequential.run_sequential(sequence)
    assert main(["report", str(sequence)]) == 0


@pytest.mark.slow
def test_interrupted_stage_resumes_identically(sequence):
    stage = sequence / "sequential"
    before = _table(sequence, "step_metrics")
    unit = stage / "mlp" / "seed_7"
    untouched = (stage / "mlp" / "seed_42" / "step_metrics.csv").stat().st_mtime_ns
    (stage / "completed.json").unlink()
    (unit / "done.json").unlink()
    with pytest.raises(RuntimeError, match="different options"):
        sequential.run_sequential(sequence, depth=2)
    sequential.run_sequential(sequence, sweeps=True)
    assert (stage / "mlp" / "seed_42" / "step_metrics.csv").stat().st_mtime_ns == untouched
    after = _table(sequence, "step_metrics")
    timing = [column for column in before if "seconds" in column or "speedup" in column]
    pd.testing.assert_frame_equal(before.drop(columns=timing), after.drop(columns=timing))


@pytest.fixture
def unit(finished, tmp_path):
    return sequential._Unit(FinishedRun.open(finished, "cpu"), "mlp", 42, tmp_path, True)


@pytest.mark.slow
def test_deleted_data_never_influences_later_steps(unit):
    """Corrupting a domain after its deletion must not change any later model."""

    order = unit.names[:3]
    methods = sequential.select_methods(unit.config, None, sweeps=True)
    clean = {method[0]: unit.sequence(method, order) for method in methods}
    original_delete = unit.delete

    def corrupted_delete(method, state, target, domains, traces, history):
        saved = {name: unit.domains[name].x_train.copy() for name in history}
        for name in history:
            assert name not in domains and name not in (traces or {})
            unit.domains[name].x_train[:] = np.nan
        try:
            return original_delete(method, state, target, domains, traces, history)
        finally:
            for name, values in saved.items():
                unit.domains[name].x_train[:] = values

    unit.delete = corrupted_delete
    unit._original_fishers.clear()
    for method in methods:
        for left, right in zip(clean[method[0]], unit.sequence(method, order), strict=True):
            for name, value in left.state.items():
                assert torch.equal(value, right.state[name]), method[0]


@pytest.mark.slow
def test_rollback_removes_logged_repair_updates(unit):
    """With repair logged, undoing every update returns to the initialization."""

    method = ("rollback_repair", "rollback_repair", {})
    first, second = unit.names[:2]
    result, _, traces = unit.delete(
        method, unit.original, first, unit.domains, unit.deltas, []
    )
    assert set(traces) == set(unit.names) - {first}
    assert any(not torch.equal(traces[second][k], unit.deltas[second][k]) for k in traces[second])
    undone = {name: value.clone() for name, value in result.state_dict.items()}
    for trace in traces.values():
        for name, value in trace.items():
            undone[name] -= value
    for name, value in undone.items():
        torch.testing.assert_close(value, unit.initial[name], atol=1e-5, rtol=0)


@pytest.mark.slow
def test_divergence_is_recorded_not_fatal(unit, monkeypatch):
    calls = []

    def explode(*args, **kwargs):
        calls.append(1)
        raise FloatingPointError("Non-finite objective")

    monkeypatch.setattr(unlearning, "run_scrub_r", explode)
    steps = unit.sequence(("scrub_r", "scrub_r", {}), unit.names[:3])
    assert [step.status for step in steps] == ["diverged", "diverged_earlier", "diverged_earlier"]
    assert len(calls) == 1
    tables = {name: [] for name in sequential.UNIT_TABLES}
    sequential._sequence_rows({}, unit, unit.names[:3], "scrub_r", steps, tables)
    assert tables["trajectory_summary"][0]["first_step_failing_moderate_audit"] == 1


@pytest.mark.slow
def test_settings_are_recorded(sequence):
    settings = json.loads((sequence / "sequential" / "settings.json").read_text())
    assert settings["depth"] == 3 and len(settings["orders"]) == 4
