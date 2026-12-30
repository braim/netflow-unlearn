"""One model per network: trained on that network alone and measured like the shared ones."""

import numpy as np
import pandas as pd
import pytest
import torch

from netflow_unlearning.cli import main
from netflow_unlearning.evaluation import classification_metrics
from netflow_unlearning.separate_models import OWN, own_model
from netflow_unlearning.stage import ORIGINAL, RETRAINED, FinishedRun, load_checkpoint

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def results(finished, main_files):
    before = main_files()
    assert main(["extras", str(finished), "separate-models"]) == 0
    assert main_files() == before, "the stage modified files of the main run"

    def table(name):
        return pd.read_csv(finished / f"{name}.csv", float_precision="round_trip")

    return table


def test_an_own_model_depends_on_its_network_only(finished, results, tmp_path):
    """Training again with garbage in all other networks gives the same model."""

    run = FinishedRun.open(finished, "cpu")
    name = list(run.domains)[1]
    for other, split in run.domains.items():
        if other != name:
            split.x_train[:] = np.nan
    again, _ = own_model(run, "mlp", 7, name, tmp_path, reuse=False)
    saved = finished / "separate_models/mlp/seed_7" / f"only_{name}.pt"
    if saved.exists():  # otherwise the stage has read the model of the sequential stage
        state = load_checkpoint(saved)["state_dict"]
        assert all(torch.equal(value, state[key]) for key, value in again.items())
    assert all(torch.isfinite(value).all() for value in again.values())


def test_own_models_are_measured_on_their_own_network(finished, results, tmp_path):
    rows = results("separate_models/by_network")
    assert set(rows["model"]) == {ORIGINAL, RETRAINED, OWN}
    own = rows[rows["model"] == OWN]
    assert (own["evaluation_scope"] == "retained").all()
    assert not own["operating_point"].str.startswith("shared").any()

    run = FinishedRun.open(finished, "cpu")
    usual = own[(own["operating_point"] == "p>=0.5") & (own["seed"] == 42)]
    for (architecture, name), group in usual.groupby(["architecture", "evaluation_domain"]):
        state, _ = own_model(run, architecture, 42, name, tmp_path)
        split = run.domains[name]
        output = run.predict(architecture, state, {"test": split.x_test})["test"]
        expected = classification_metrics(split.y_test, output)
        assert len(group) == 3  # it stays in three of the four departures
        np.testing.assert_allclose(group["f1_attack"], expected["f1_attack"], atol=1e-12)
        np.testing.assert_allclose(group["recall"], expected["recall_attack"], atol=1e-12)


def test_differences_are_taken_from_the_retrained_networks(results):
    summary = results("separate_models/summary")
    main_run = results("summary").drop_duplicates(["architecture", "seed", "forgotten_domain"])
    for name, architecture in (("mlp", "mlp"), ("transformer", "numerical_feature_transformer")):
        joined = summary[summary["architecture"] == architecture].merge(
            main_run, on=["architecture", "seed", "forgotten_domain"]
        )
        assert len(joined) == 3 * 2 * 4  # models, seeds, departures
        np.testing.assert_allclose(
            joined[f"f1_vs_{name}"], joined["f1"] - joined["retrained_retained_macro_f1"],
            atol=1e-12,
        )
