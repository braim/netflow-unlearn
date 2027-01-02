"""Sums detector: departures are exact, the detector is what it claims to be, and it is
measured like the neural networks."""

import numpy as np
import pandas as pd
import pytest

from netflow_unlearning import sum_detector
from netflow_unlearning.cli import main
from netflow_unlearning.false_alarms import cutoff_for_rate
from netflow_unlearning.stage import FinishedRun
from netflow_unlearning.sum_detector import (
    AFTER,
    BEFORE,
    DETECTOR,
    EITHER,
    OWN,
    RandomFeatures,
    Table,
    add_up,
    any_alarm,
    build_table,
    detector_scores,
    solve_detector,
)


@pytest.fixture(scope="module")
def flows():
    """Made-up flows, also with negative inputs. No single input shows the class."""

    x = np.tanh(np.random.default_rng(5).normal(size=(6000, 5))).astype(np.float32)
    return x, (x[:, 0] * x[:, 1] > 0).astype(np.int64)


def test_subtracting_a_network_leaves_exactly_the_others(flows):
    x, y = flows
    features = RandomFeatures(5, seed=3, units=64)
    parts = {"first": slice(0, 900), "leaving": slice(900, 2500), "last": slice(2500, None)}
    tables = {name: build_table(features, x[part], y[part]) for name, part in parts.items()}
    total = add_up(tables)
    stay = np.r_[0:900, 2500:6000]
    order = np.random.default_rng(1).permutation(stay)  # one by one, mixed, other batches
    rebuilt = build_table(features, x[order], y[order], batch_size=97)

    for remaining in (total - tables["leaving"], tables["last"] + tables["first"]):
        assert np.array_equal(remaining.products, rebuilt.products)
        assert np.array_equal(remaining.signed, rebuilt.signed)
        assert remaining.flows == rebuilt.flows == len(stay)
        assert remaining.checksum() == rebuilt.checksum()
        assert np.array_equal(solve_detector(remaining), solve_detector(rebuilt))
    assert total.checksum() != rebuilt.checksum()
    assert np.array_equal(total.products, np.rint(total.products))


def test_a_smaller_detector_is_a_corner_of_a_larger_one(flows):
    large, small = (RandomFeatures(5, seed=3, units=units) for units in (64, 16))
    corner = build_table(large, *flows).corner(small.size)
    assert corner.checksum() == build_table(small, *flows).checksum()


def test_the_solution_is_ridge_regression(flows):
    x, y = flows
    features = RandomFeatures(5, seed=3, units=32)
    plain = features(x) / sum_detector.STEP
    penalty = sum_detector.SMOOTHING * np.mean((plain**2).sum(axis=0))
    rows = np.vstack([plain, np.sqrt(penalty) * np.eye(features.size)])
    target = np.concatenate([np.where(y == 1, 1.0, -1.0), np.zeros(features.size)])
    expected = plain @ np.linalg.lstsq(rows, target, rcond=None)[0]
    weights = solve_detector(build_table(features, x, y))
    np.testing.assert_allclose(detector_scores(features, weights, x), expected, atol=1e-6)


def test_it_learns_a_rule_that_no_linear_detector_can(flows):
    x, y = flows
    for units, enough in ((256, True), (0, False)):  # without units it is linear
        features = RandomFeatures(5, seed=3, units=units)
        weights = solve_detector(build_table(features, x[:4000], y[:4000]))
        alarms = detector_scores(features, weights, x[4000:]) >= 0
        assert (np.mean(alarms == y[4000:]) > 0.9) == enough


def test_tables_too_large_for_exact_numbers_are_refused():
    def table(largest):
        return Table(np.diag([largest, 1.0]), np.zeros(2), 1)

    assert (table(2.0**52) + table(2.0**51)).flows == 2
    with pytest.raises(OverflowError):
        table(2.0**52) + table(2.0**52)


def test_any_alarm_keeps_one_false_alarm_budget():
    rng = np.random.default_rng(0)
    detectors = [
        {"validation": rng.normal(size=1000), "test": np.array(test)}
        for test in ([9.0, 0.0, 0.0, 0.0], [0.0, 9.0, 0.0, 0.0], [0.0, 0.0, 9.0, 0.0])
    ]
    for count in (1, 2, 3):
        combined = any_alarm(*detectors[:count])
        for rate in (0.05, 0.01):
            cutoff = cutoff_for_rate(combined["validation"], rate)
            assert 0 < np.mean(combined["validation"] > cutoff) <= rate
            found = [number < count for number in range(4)]
            assert list(combined["test"] > cutoff) == found


def test_unseen_attacks_are_those_missing_from_the_own_training_flows():
    base = {"seed": 1, "forgotten_domain": "A", "evaluation_scope": "retained"}
    enough = {"enough_flows_for_cutoff": True, "enough_flows_for_false_alarms": True}
    networks, types = [], []
    for architecture, model, caught in (("mlp", "retrained", 0.5), (DETECTOR, AFTER, 0.8)):
        detector = {**base, "architecture": architecture, "model": model}
        for point in ("p>=0.5", "own@1%", "own@0.1%"):
            row = {**detector, "operating_point": point}
            networks += [
                {**row, **enough, "evaluation_domain": name, "f1_attack": 0.7, "recall": 0.6,
                 "false_alarm_rate": 0.01}
                for name in ("B", "C")
            ]
            types += [
                {**row, "train_flows": 0, "counted": True, "recall": caught},
                {**row, "train_flows": 9, "counted": True, "recall": 0.0},  # seen
                {**row, "train_flows": 0, "counted": False, "recall": 0.0},  # too few flows
                {**row, "train_flows": 0, "counted": True, "recall": 0.0,
                 "evaluation_scope": "forgotten"},
            ]
    summary = sum_detector.compare_detectors(
        {"by_network": pd.DataFrame(networks), "by_attack_type": pd.DataFrame(types)}
    )["summary"].set_index("model")
    column = "unseen_attack_recall_at_1%"
    assert summary[column].to_dict() == {"retrained": 0.5, AFTER: 0.8}
    assert summary.loc[AFTER, f"{column}_vs_mlp"] == pytest.approx(0.3)
    assert summary.loc[AFTER, "f1_vs_mlp"] == 0


# --- on a finished run ---------------------------------------------------------------


@pytest.fixture(scope="module")
def results(finished, main_files):
    before = main_files()
    assert main(["extras", str(finished), "sum-detector"]) == 0
    assert main_files() == before, "the stage modified files of the main run"

    def table(name):
        return pd.read_csv(finished / f"{name}.csv", float_precision="round_trip")

    return table


@pytest.mark.slow
def test_neural_networks_get_the_numbers_of_the_main_run(results):
    rows = results("sum_detector/by_network")
    keys = ["architecture", "seed", "forgotten_domain", "model", "evaluation_domain"]
    usual = rows[(rows["operating_point"] == "p>=0.5") & (rows["architecture"] != DETECTOR)]
    joined = usual.merge(results("all_classification_metrics"), on=keys, validate="1:1")
    assert len(joined) == len(usual) == 2 * 2 * 4 * 2 * 4
    np.testing.assert_allclose(joined["f1_attack_x"], joined["f1_attack_y"], atol=1e-12)
    np.testing.assert_allclose(joined["recall"], joined["recall_attack"], atol=1e-12)


@pytest.mark.slow
def test_differences_are_taken_from_the_retrained_networks(results):
    summary = results("sum_detector/summary")
    keys = ["seed", "forgotten_domain"]
    retrained = results("summary").drop_duplicates(["architecture", *keys])
    for name, architecture in (("mlp", "mlp"), ("transformer", "numerical_feature_transformer")):
        gold = retrained[retrained["architecture"] == architecture]
        joined = summary.merge(gold[[*keys, "retrained_retained_macro_f1"]], on=keys)
        assert len(joined) == len(summary)
        np.testing.assert_allclose(
            joined[f"f1_vs_{name}"], joined["f1"] - joined["retrained_retained_macro_f1"],
            atol=1e-12,
        )
    detectors = summary[summary["architecture"] == DETECTOR].groupby("model").size()
    assert set(detectors) == {2 * 4} and {BEFORE, AFTER, OWN, EITHER} < set(detectors.index)
    assert len(detectors) == 4 + 2  # and the two other sizes
    f1 = summary.set_index("model")["f1"]
    assert f1[EITHER].isna().all() and f1.drop(EITHER).notna().all()


@pytest.mark.slow
def test_a_departed_network_had_no_influence(finished, results):
    """The remaining table is the one of a run in which that network's flows are garbage."""

    departures = results("sum_detector/departures").set_index(["seed", "forgotten_domain"])
    run = FinishedRun.open(finished, "cpu")
    for (seed, leaving), row in departures.iterrows():
        kept = run.domains[leaving].x_train.copy()
        run.domains[leaving].x_train[:] = np.nan
        features = RandomFeatures(run.prepared.input_dim, seed, sum_detector.UNITS)
        others = add_up({
            name: build_table(features, split.x_train, split.y_train)
            for name, split in run.domains.items() if name != leaving
        })
        run.domains[leaving].x_train[:] = kept
        assert np.isfinite(others.products).all()
        assert others.checksum() == row["checksum_after_departure"]
        assert row["checksum_after_departure"] == row["checksum_rebuilt_without_it"]
        assert row["remaining_flows"] == others.flows
    assert departures["checksum_after_departure"].nunique() == len(departures) == 2 * 4


@pytest.mark.slow
def test_groups_agree_with_departures(results):
    rows = results("sum_detector/by_network")
    rows = rows[(rows["architecture"] == DETECTOR) & (rows["evaluation_scope"] == "retained")]
    names = list(rows["evaluation_domain"].unique())
    order = {name: number for number, name in enumerate(
        results("sum_detector/by_group")["evaluation_domain"].iloc[::3].unique()
    )}
    present = {
        BEFORE: lambda row: names,
        AFTER: lambda row: [name for name in names if name != row["forgotten_domain"]],
        OWN: lambda row: [row["evaluation_domain"]],
    }
    rows = rows[rows["model"].isin(present) & ~rows["operating_point"].str.startswith("shared")]
    rows = rows.assign(present=[
        " + ".join(sorted(present[row["model"]](row), key=order.get)) for _, row in rows.iterrows()
    ])
    groups = results("sum_detector/by_group")
    assert groups["present"].nunique() == 2**4 - 1
    keys = ["seed", "present", "evaluation_domain", "operating_point"]
    joined = rows.merge(groups, on=keys, validate="m:1")
    assert len(joined) == len(rows) > 0
    for measure in ("f1_attack", "recall", "false_alarm_rate", "cutoff"):
        np.testing.assert_allclose(joined[f"{measure}_x"], joined[f"{measure}_y"], atol=1e-12)
