"""SSD-type dampening must hit exactly the selected weights, on every device present."""

import numpy as np
import pytest
import torch
from torch import nn

from netflow_unlearning.unlearning import _apply_ssd_rule

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dampening", [1.0, 0.3])
def test_dampening_matches_the_formula(device, dampening):
    rng = np.random.default_rng(0)
    alpha = 2.0
    model = nn.Sequential(nn.Linear(47, 128), nn.LayerNorm(128), nn.Linear(128, 2))
    before = {name: value.detach().numpy().copy() for name, value in model.named_parameters()}
    retained, deleted = (
        {
            name: (rng.lognormal(size=value.shape) * (rng.random(value.shape) > 0.1)).astype("f4")
            for name, value in before.items()
        }
        for _ in range(2)
    )
    _apply_ssd_rule(
        model.to(device),
        {name: torch.from_numpy(value) for name, value in retained.items()},
        {name: torch.from_numpy(value) for name, value in deleted.items()},
        alpha, dampening, 1e-12,
    )
    for name, value in model.named_parameters():
        after = value.detach().cpu().numpy()
        chosen = deleted[name] > alpha * retained[name]
        assert 0 < chosen.sum() < chosen.size
        assert np.array_equal(after[~chosen], before[name][~chosen]), name
        factor = np.minimum(dampening * retained[name][chosen] / deleted[name][chosen], 1.0)
        np.testing.assert_allclose(after[chosen], before[name][chosen] * factor, rtol=1e-5)
