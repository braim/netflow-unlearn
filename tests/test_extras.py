"""Optional stages: numbers agree with the main run, controls are fair, nothing is lost."""

import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from netflow_unlearning import extras, false_alarms, weight_tests
from netflow_unlearning.cli import main
from netflow_unlearning.data import DomainSplit, _attack_names
from netflow_unlearning.experiment import _scenario_seed
from netflow_unlearning.presets import EXTRAS
from netflow_unlearning.random_deletion import (
    CONTROLS,
    DELETED,
    WHOLE,
    apply_deletion,
    draw_deletion,
)
from netflow_unlearning.stage import FinishedRun
from netflow_unlearning.training import train_model
from netflow_unlearning.unlearning import run_retain_finetune

SCENARIO = ["architecture", "seed", "forgotten_domain"]


# --- parts that need no finished run -------------------------------------------------


def test_cutoff_is_the_lowest_that_respects_the_rate():
    rng = np.random.default_rng(0)
    for scores in (rng.normal(size=997), rng.integers(0, 5, 1000).astype(float), np.zeros(50)):
        for rate in (0.3, 0.01, 0.001):
            cutoff = false_alarms.cutoff_for_rate(scores, rate)
            assert np.mean(scores > cutoff) <= rate
            lower = scores[scores < cutoff]
            assert not len(lower) or np.mean(scores > lower.max()) > rate


def test_scores_keep_the_order_of_probabilities_near_one():
    certain = np.array([[1e-12, 1.0], [1e-20, 1.0], [0.5, 0.5], [0.6, 0.4], [1.0, 0.0]])
    scores = false_alarms.attack_scores(certain)
    assert list(np.argsort(scores)) == [4, 3, 2, 0, 1]
    assert list(scores > false_alarms.HALF) == [True, True, True, False, False]


def test_attack_names_are_optional():
    labels = np.array([0, 1, 1, 1, 1])
    assert _attack_names(pd.DataFrame({"LABEL": labels}), labels) is None
    assert _attack_names(pd.DataFrame({"ATTACK": labels}), labels) is None
    column = ["Benign", "DoS ", "Benign", None, "Worms"]
    names, codes = _attack_names(pd.DataFrame({"ATTACK": column}), labels)
    assert names == ["DoS", "Worms", "unspecified"]
    assert list(codes) == [-1, 0, 2, 2, 1]


@pytest.fixture(scope="module")
def dampened():
    """Made-up weights in five tensors, some of them shrunk."""

    rng = np.random.default_rng(1)
    tensor = np.repeat(np.arange(5), [600, 40, 300, 2, 58])
    weights = rng.normal(size=1000).astype(np.float32)
    shrunk = np.where(rng.random(1000) < np.abs(weights) / 3, weights * 0.25, weights)
    shrunk[5] = weights[5] * 0.7
    return weights, shrunk.astype(np.float32), rng.random(1000), tensor


def test_shuffled_dampening_differs_only_in_the_chosen_weights(dampened):
    weights, shrunk, _, tensor = dampened
    shuffled = weight_tests.shuffle_dampening(weights, shrunk, tensor, np.random.default_rng(0))
    assert not np.array_equal(shuffled, shrunk)
    for number in range(5):
        part = tensor == number
        one, other = (np.sort(values[part] / weights[part]) for values in (shrunk, shuffled))
        np.testing.assert_allclose(one, other, atol=1e-6)
    strength = [np.linalg.norm(values - weights) for values in (shrunk, shuffled)]
    assert strength[1] == pytest.approx(strength[0], rel=0.05)


def test_protected_and_restored_weights(dampened):
    weights, shrunk, importance, tensor = dampened
    layers = np.array(["first", "first", "second", "second", "third"])[tensor]
    changed = weights != shrunk
    restored = np.zeros(1000, dtype=int)
    counts = {}
    for test, setting, draw, vector in weight_tests.variants(
        weights, shrunk, importance, tensor, layers, seed=0
    ):
        if test == "shuffled":
            continue
        back = changed & (vector == weights)
        assert np.array_equal(vector[~back], shrunk[~back])
        if test == "restore_layer":
            assert set(layers[back]) == {setting}
            restored += back
        elif test == "protect_shared":
            counts[setting] = np.bincount(tensor[back], minlength=5)
            assert importance[back].min() >= importance[changed & ~back].max()
        else:
            assert np.array_equal(np.bincount(tensor[back], minlength=5), counts[setting])
    assert np.array_equal(restored, changed)  # all layers together undo everything
    assert [sum(count) for count in counts.values()] == [
        round(share * changed.sum()) for share in weight_tests.PROTECTED_SHARES
    ]


def test_selection_check_ignores_noise_but_not_mistakes():
    rng = np.random.default_rng(4)
    deleted, threshold = rng.lognormal(size=(2, 1000))
    noise = np.arange(1000) < 50
    deleted[noise] *= 1e-15
    threshold[noise] *= 1e-15
    changed = deleted > threshold
    assert weight_tests.explains_selection(changed, deleted, threshold)
    assert weight_tests.explains_selection(changed ^ noise, deleted, threshold)
    assert not weight_tests.explains_selection(np.roll(changed, 1), deleted, threshold)


@pytest.fixture(scope="module")
def networks():
    """Four networks as uneven as the real ones; feature 0 is the network number."""

    rng = np.random.default_rng(2)
    output = {}
    sizes = [(6000, 0.1), (2000, 0.75), (2500, 0.99), (7000, 0.13)]  # flows, attack share
    for number, (rows, attacks) in enumerate(sizes):
        fields = {}
        for part, count in (("train", rows), ("val", rows // 4), ("test", rows // 4)):
            fields[f"x_{part}"] = np.full((count, 3), number, dtype=np.float32)
            fields[f"y_{part}"] = (rng.random(count) < attacks).astype(np.int64)
            fields[f"{part}_indices"] = np.arange(count)
        groups = rng.integers(0, rows // 6, rows).astype(str)
        output[f"N{number}"] = DomainSplit(name=f"N{number}", train_group_ids=groups, **fields)
    return output


@pytest.mark.parametrize("control", CONTROLS)
def test_controls_delete_as_much_as_the_network_has(networks, control):
    for target, split in networks.items():
        deleted = draw_deletion(networks, target, control, seed=3)
        data = apply_deletion(networks, deleted, seed=3)
        removed = data.pop(DELETED)
        size = len(split.y_train)
        if control == "conversations":
            assert 0.99 * size <= len(removed.y_train) <= size
        else:
            assert len(removed.y_train) == size
        if control == "class-matched":
            assert removed.y_train.sum() == split.y_train.sum()

        for name, before in networks.items():  # every flow is deleted or kept, never both
            both = np.concatenate([data[name].train_indices, before.train_indices[deleted[name]]])
            assert np.array_equal(np.sort(both), before.train_indices)
            assert data[name].y_test is before.y_test
            if control == "conversations":
                groups = before.train_group_ids
                assert not set(groups[deleted[name]]) & set(groups[~deleted[name]])

        def mix(part):  # share of each network and class
            cells = 2 * getattr(removed, f"x_{part}")[:, 0] + getattr(removed, f"y_{part}")
            return np.bincount(cells.astype(int), minlength=8) / len(cells)

        np.testing.assert_allclose(mix("test"), mix("train"), atol=0.02)
        np.testing.assert_allclose(mix("val"), mix("train"), atol=0.02)


def test_command_line_checks_extras_before_running(capsys):
    assert main(["run", "--dry-run", "--extras", "all"]) == 0
    assert "random-deletion adds 16 retrainings" in capsys.readouterr().out
    for bad in (
        ["run", "--dry-run", "--extras", "typo"],
        ["run", "--dry-run", "--extras", "none", "false-alarms"],
        ["run", "--dry-run", "--extras", "weight-tests", "--methods", "scrub_r"],
        ["extras", "anywhere", "typo"],
        ["extras", "anywhere", "weight-tests", "--controls", "random"],
    ):
        with pytest.raises(SystemExit):
            main(bad)


def test_a_run_prints_its_model_size_and_what_it_leaves_out(capsys):
    def printed(*options):
        assert main(["run", "--mode", "full", "--dry-run", *options]) == 0
        before, after = capsys.readouterr().out.split("NOT included in this command:")
        return before, [line for line in after.splitlines() if line.startswith("  - ")]

    before, missing = printed()
    assert "Model size: paper" in before
    assert len(missing) == 7
    for option in ("--model-scale large", "--extras sum-detector", "--extras separate-models",
                   "--extras sisa", "--extras weight-tests", "--extras random-deletion",
                   "--sequential"):
        assert any(f"({option})" in line for line in missing)

    before, missing = printed(
        "--model-scale", "large", "--extras", "all", "--sequential", "--methods", "scrub_r", "dc_ssd"
    )
    assert "Model size: large" in before
    assert len(missing) == 3
    assert "(--model-scale paper)" in missing[0]
    assert "--controls random class-matched conversations" in missing[1]
    assert "retain_finetune" in missing[2] and "scrub_r" not in missing[2]


@pytest.mark.slow
def test_a_failing_stage_does_not_stop_the_others(finished, tmp_path, monkeypatch, capsys):
    for name in ("completed.json", "resolved_config.json"):
        shutil.copy(finished / name, tmp_path)
    ran = []

    def explode(run):
        raise ValueError("broken")

    monkeypatch.setattr(extras, "run_false_alarms", explode)
    monkeypatch.setattr(extras, "run_retrain_noise", lambda run: ran.append(run.path))
    assert main(["extras", str(tmp_path)]) == 1
    assert ran == [tmp_path.resolve()]
    assert "FAILED: false-alarms" in capsys.readouterr().out


# --- all stages on a finished run ----------------------------------------------------


@pytest.fixture(scope="module")
def results(finished, main_files):
    before = main_files()
    assert main(["extras", str(finished), "all", "--controls", *CONTROLS]) == 0
    assert main_files() == before, "a stage modified files of the main run"

    def table(name):
        return pd.read_csv(finished / f"{name}.csv", float_precision="round_trip")

    return table


def _same(joined, pairs):
    assert len(joined)
    for mine, theirs in pairs.items():
        np.testing.assert_allclose(joined[mine], joined[theirs], atol=1e-12, err_msg=mine)


@pytest.mark.slow
def test_false_alarms_agree_with_the_main_run(results):
    networks = results("false_alarms/by_network")
    keys = [*SCENARIO, "model", "evaluation_domain"]
    usual = networks[networks["operating_point"] == "p>=0.5"]
    metrics = results("all_classification_metrics")
    metrics = metrics[metrics["evaluation_domain"] != "RETAINED_MACRO"]
    joined = usual.merge(metrics, on=keys, validate="1:1")
    assert len(joined) == len(usual) == len(metrics)
    _same(joined, {"recall": "recall_attack"})
    own = networks["operating_point"].str.startswith("own")
    assert not (own & (networks["evaluation_scope"] == "forgotten")).any()

    # Per attack, the caught flows add up to the overall recall.
    types = results("false_alarms/by_attack_type")
    assert set(types["attack_type"]) == {"DoS", "Scanning"}
    assert types["evaluation_domain"].nunique() == 3  # the fourth network names no attacks
    types["caught"] = types["recall"] * types["test_flows"]
    totals = types.groupby([*keys, "operating_point"])[["caught", "test_flows"]].sum()
    joined = networks.merge(totals.reset_index(), on=[*keys, "operating_point"], validate="1:1")
    joined["added_up"] = joined["caught"] / joined["test_flows"]
    _same(joined, {"added_up": "recall", "test_flows": "test_attack_flows"})


@pytest.mark.slow
def test_retraining_noise_uses_the_main_runs_distances(results):
    noise = results("retrain_noise/method_vs_noise")
    noise = noise.pivot(
        index=["architecture", "forgotten_domain", "method"],
        columns="measure", values="distance_from_retraining",
    ).reset_index()
    summary = results("summary")
    summary = summary.groupby(["architecture", "forgotten_domain", "method"])[[
        "method_abs_retained_f1_gap_from_retrained", "method_abs_mia_auc_gap_from_retrained",
    ]].mean().reset_index()
    joined = noise.merge(summary, on=["architecture", "forgotten_domain", "method"])
    assert len(joined) == len(summary)
    _same(joined, {
        "retained_abs_f1_gap": "method_abs_retained_f1_gap_from_retrained",
        "abs_mia_auc_gap": "method_abs_mia_auc_gap_from_retrained",
    })


@pytest.mark.slow
def test_weight_tests_start_from_the_main_runs_models(results):
    tests = results("weight_tests/weight_tests")
    joined = tests.merge(results("summary"), on=[*SCENARIO, "method"])
    assert len(joined) == len(tests)
    _same(joined[joined["test"] == "dampened"], {
        "retained_f1": "method_retained_macro_f1",
        "forgotten_f1": "method_forgotten_f1",
        "abs_mia_auc_gap": "method_abs_mia_auc_gap_from_retrained",
    })
    _same(joined[joined["test"] == "original"], {"retained_f1": "original_retained_macro_f1"})
    counts = tests.pivot_table(
        index=[*SCENARIO, "method"], columns="test", values="changed_weights_fraction"
    )
    np.testing.assert_allclose(counts["shuffled"], counts["dampened"], atol=1e-12)
    np.testing.assert_allclose(counts["protect_random"], counts["protect_shared"], atol=1e-12)


@pytest.mark.slow
def test_whole_network_side_is_the_main_run(results):
    rows = results("random_deletion/by_deletion")
    assert (rows["status"] == "ok").all()
    assert set(rows["deletion"]) == {WHOLE, *CONTROLS}
    assert (rows.groupby([*SCENARIO, "method"]).size() == 1 + len(CONTROLS)).all()
    joined = rows[rows["deletion"] == WHOLE].merge(results("summary"), on=[*SCENARIO, "method"])
    _same(joined, {
        "f1": "method_retained_macro_f1",
        "abs_f1_gap": "method_abs_retained_f1_gap_from_retrained",
        "mia_auc": "method_mia_auc",
        "abs_mia_auc_gap": "method_abs_mia_auc_gap_from_retrained",
    })
    compared = results("random_deletion/whole_vs_control")
    compared["expected"] = compared["whole_network_abs_f1_gap"] - compared["control_abs_f1_gap"]
    _same(compared, {"extra_abs_f1_gap": "expected"})
    joined = compared.merge(
        rows, left_on=[*SCENARIO, "method", "control"], right_on=[*SCENARIO, "method", "deletion"]
    )
    assert len(joined) == len(compared)
    _same(joined, {
        "control_abs_f1_gap": "abs_f1_gap", "control_abs_mia_auc_gap": "abs_mia_auc_gap",
    })


@pytest.mark.slow
def test_deleted_flows_cannot_influence_retraining(finished, results):
    """Retraining on corrupted deleted flows must give the model saved by the stage."""

    run = FinishedRun.open(finished, "cpu")
    target, control = list(run.domains)[1], "class-matched"
    seed = _scenario_seed(42, target, f"deletion|{control}")
    deleted = draw_deletion(run.domains, target, control, seed)
    for name, split in run.domains.items():
        split.x_train[deleted[name]] = np.nan
    model = run.new_model("mlp", 42, run.original("mlp", 42)["initial_state_dict"])
    again = train_model(
        model, apply_deletion(run.domains, deleted, seed), run.config.training, run.device, 42,
        domain_names=list(run.domains), deterministic=True,
    )
    place = finished / "random_deletion/mlp/seed_42" / f"{control}_as_{target}"
    saved = torch.load(place / "retrained_gold.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(value, saved[name]) for name, value in again.state_dict.items())


@pytest.mark.slow
def test_timed_finetuning_is_reproducible_and_continues_the_plain_one(finished):
    run = FinishedRun.open(finished, "cpu")
    target = list(run.domains)[0]
    cost = pd.read_csv(finished / "all_efficiency.csv")
    cost = cost[(cost[SCENARIO] == ["mlp", 42, target]).all(axis=1)].set_index("method")
    assert cost.loc["retain_finetune_timed", "online_seconds"] >= (
        cost.loc["scrub_r", "online_seconds"]
    )
    for method in ("retain_finetune", "retain_finetune_timed"):
        again = run_retain_finetune(
            run.new_model("mlp", 42), run.state("mlp", 42, target, "original"), target,
            run.domains, run.config.training, run.config.unlearning, run.device,
            _scenario_seed(42, target, "retain_finetune"),
            max_steps=int(cost.loc[method, "online_optimizer_steps"]),
        )
        saved = run.state("mlp", 42, target, method)
        assert all(torch.equal(value, saved[name]) for name, value in again.state_dict.items())


@pytest.mark.slow
def test_finished_stages_are_kept_and_interrupted_ones_continue(finished, results, capsys):
    assert main(["extras", str(finished), "all"]) == 0
    assert capsys.readouterr().out.count("already complete, skipped") == len(EXTRAS)
    assert main(["report", str(finished)]) == 0

    before = results("random_deletion/by_deletion")
    folder = finished / "random_deletion"
    units = sorted(folder.rglob("done.json"))
    kept, lost = units[0], units[-1]
    written = kept.stat().st_mtime_ns
    (folder / "completed.json").unlink()
    lost.unlink()
    assert main(["extras", str(finished), "random-deletion"]) == 1  # other controls: refused
    assert "different options" in capsys.readouterr().err
    assert main(["extras", str(finished), "random-deletion", "--controls", *CONTROLS]) == 0
    assert kept.stat().st_mtime_ns == written and lost.exists()
    pd.testing.assert_frame_equal(before, results("random_deletion/by_deletion"))
