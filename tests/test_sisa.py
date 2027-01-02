"""SISA: the models of the networks that stay vote, and are measured like all others."""

import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from netflow_unlearning import separate_models
from netflow_unlearning.cli import main
from netflow_unlearning.evaluation import classification_metrics
from netflow_unlearning.false_alarms import HALF, attack_scores
from netflow_unlearning.separate_models import OWN, own_model
from netflow_unlearning.sisa import ANY, AVERAGE, BEFORE, MAJORITY, VOTES, _member, vote
from netflow_unlearning.stage import ORIGINAL, RETRAINED, FinishedRun

MEASURES = ("f1_attack", "recall", "false_alarm_rate", "cutoff")


def answers(*attack):
    """Class probabilities of one model, the same for both parts."""

    attack = np.array(attack, dtype=np.float32)
    return dict.fromkeys(("test", "validation"), np.column_stack([1 - attack, attack]))


def test_the_average_and_the_majority_can_disagree():
    members = [answers(0.95, 0.9, 0.2), answers(0.3, 0.8, 0.1), answers(0.4, 0.1, 0.9)]
    alarms = {rule: list(vote(rule, members)["test"] > HALF) for rule in (AVERAGE, MAJORITY)}
    assert alarms == {AVERAGE: [True, True, False], MAJORITY: [False, True, False]}
    with pytest.raises(ValueError, match="Unknown vote"):
        vote("weighted", members)


def test_votes_follow_their_definitions():
    rng = np.random.default_rng(0)
    for count in (1, 2, 3, 4):
        raw = rng.uniform(size=(count, 500)).astype(np.float32)
        members = [answers(*row) for row in raw]
        average, majority = (vote(rule, members)["test"] for rule in (AVERAGE, MAJORITY))
        np.testing.assert_array_equal(average > HALF, raw.astype(float).mean(axis=0) >= 0.5)
        for cutoff in (HALF, -1.0, 1.5):
            alarms = sum(attack_scores(one["test"]) > cutoff for one in members)
            decided = 2 * alarms != count  # a tie is left to the two models in the middle
            np.testing.assert_array_equal(
                (majority > cutoff)[decided], (2 * alarms > count)[decided]
            )
            assert decided.all() == (count % 2 == 1)


# --- on a finished run ---------------------------------------------------------------


@pytest.fixture(scope="module")
def results(finished):
    def files():
        return {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in finished.rglob("*") if path.is_file()
        }

    assert main(["extras", str(finished), "separate-models"]) == 0
    before = files()
    assert main(["extras", str(finished), "sisa"]) == 0
    after = files()
    assert before == {path: after[path] for path in before}, "the stage changed older files"
    assert {path.relative_to(finished).parts[0] for path in set(after) - set(before)} == {"sisa"}

    def table(name):
        return pd.read_csv(finished / f"{name}.csv", float_precision="round_trip")

    return table


@pytest.mark.slow
def test_own_and_shared_models_get_the_numbers_of_the_earlier_stage(results):
    """The models are read from files, and measured exactly as ``separate_models`` does."""

    assert set(results("sisa/by_network")["model"]) == {ORIGINAL, RETRAINED, OWN, BEFORE, *VOTES}
    for name in ("by_network", "by_attack_type"):
        rows = results(f"sisa/{name}")
        rows = rows[rows["model"].isin([ORIGINAL, RETRAINED, OWN])]
        keys = [key for key in rows if rows[key].dtype == object] + ["seed"]
        pair = [
            table.sort_values(keys, ignore_index=True)
            for table in (rows, results(f"separate_models/{name}"))
        ]
        pd.testing.assert_frame_equal(*pair, check_exact=True, check_dtype=False)


@pytest.mark.slow
def test_votes_match_a_calculation_by_hand(finished, results, tmp_path):
    """Only the models that stay are used, so a departed model cannot have a say."""

    run = FinishedRun.open(finished, "cpu")
    names = list(run.domains)
    rows = results("sisa/by_network").set_index(
        ["architecture", "seed", "forgotten_domain", "model", "evaluation_domain",
         "operating_point"]
    ).sort_index()
    compared = 0
    for architecture in run.config.models.architectures:
        attack = {}
        for member in names:
            state, _ = own_model(run, architecture, 42, member, tmp_path)
            output = run.predict(architecture, state, {
                f"{part}|{name}": values
                for name, split in run.domains.items()
                for part, values in (
                    ("test", split.x_test), ("benign", split.x_val[split.y_val == 0])
                )
            })
            attack[member] = {key: values[:, 1].astype(float) for key, values in output.items()}
        for leaving in names:
            for model, voters in (
                (AVERAGE, [name for name in names if name != leaving]), (BEFORE, names)
            ):
                for name in names:
                    test, benign = (
                        np.mean([attack[member][f"{part}|{name}"] for member in voters], axis=0)
                        for part in ("test", "benign")
                    )
                    truth = run.domains[name].y_test
                    expected = classification_metrics(truth, np.column_stack([1 - test, test]))
                    at = (architecture, 42, leaving, model, name)
                    row = rows.loc[(*at, "p>=0.5")]
                    assert row["f1_attack"] == pytest.approx(expected["f1_attack"], abs=1e-12)
                    assert row["recall"] == pytest.approx(expected["recall_attack"], abs=1e-12)
                    if name == leaving:
                        assert (*at, "own@1%") not in rows.index
                        continue
                    highest = np.sort(benign)[::-1]
                    for rate, point in ((0.01, "own@1%"), (0.001, "own@0.1%")):
                        alarms = test > highest[int(rate * len(highest))]
                        row = rows.loc[(*at, point)]
                        assert row["recall"] == pytest.approx(alarms[truth == 1].mean())
                        assert row["false_alarm_rate"] == pytest.approx(alarms[truth == 0].mean())
                        compared += 1
    assert compared == 2 * 4 * 2 * 3 * 2


@pytest.mark.slow
def test_groups_agree_with_departures(results):
    rows = results("sisa/by_network")
    rows = rows[(rows["evaluation_scope"] == "retained")
                & ~rows["operating_point"].str.startswith("shared")
                & ~rows["model"].isin([ORIGINAL, RETRAINED])]
    groups = results("sisa/by_group")
    names = groups.loc[groups["networks_present"] == 4, "present"].iloc[0].split(" + ")

    def present(row):
        if row["model"] == OWN:
            return row["evaluation_domain"]
        return " + ".join(
            name for name in names if row["model"] == BEFORE or name != row["forgotten_domain"]
        )

    rows = rows.assign(
        present=[present(row) for _, row in rows.iterrows()],
        model=rows["model"].replace({OWN: AVERAGE, BEFORE: AVERAGE}),
    )
    assert groups["present"].nunique() == 2**4 - 1
    for _, group in groups.iterrows():
        assert group["evaluation_domain"] in group["present"].split(" + ")
    keys = ["architecture", "seed", "model", "present", "evaluation_domain", "operating_point"]
    joined = rows.merge(groups, on=keys, validate="m:1")
    assert len(joined) == len(rows) > 0
    for measure in MEASURES:
        np.testing.assert_allclose(joined[f"{measure}_x"], joined[f"{measure}_y"], atol=1e-12)

    # A group of one is that network's own model, whatever the vote.
    alone = groups[groups["networks_present"] == 1].pivot(
        index=[key for key in keys if key != "model"], columns="model", values="recall"
    )
    np.testing.assert_allclose(alone[AVERAGE], alone[MAJORITY], atol=1e-12)
    strict = alone[alone.index.get_level_values("operating_point") != "p>=0.5"]
    np.testing.assert_allclose(strict[AVERAGE], strict[ANY], atol=1e-12)


@pytest.mark.slow
def test_any_alarm_has_only_cutoffs_of_its_own(results):
    rows = results("sisa/by_network")
    assert set(rows.loc[rows["model"] == ANY, "operating_point"]) == {"own@1%", "own@0.1%"}
    summary = results("sisa/summary").set_index("model")["f1"]
    assert summary[ANY].isna().all() and summary.drop(ANY).notna().all()


@pytest.mark.slow
def test_models_are_read_or_trained_again_with_the_same_result(
    finished, results, tmp_path, monkeypatch
):
    run = FinishedRun.open(finished, "cpu")
    name = list(run.domains)[2]
    read, source = _member(run, "mlp", 42, name, tmp_path)
    assert source["source"] in ("separate_models stage", "sequential stage")
    monkeypatch.setattr(separate_models, "STAGE", "not_run_yet")
    again, source = _member(run, "mlp", 42, name, tmp_path)
    assert source["source"] in ("this stage", "sequential stage")
    assert read.keys() == again.keys()
    assert all(torch.equal(value, again[key]) for key, value in read.items())
