import pytest
import numpy as np
from omegaconf import OmegaConf

from model.base_state import Context
from model.rl.plugins.mcts.selection.puct import PUCTSelection
from model.rl.plugins.mcts.noise.dirichlet import DirichletNoise
from model.rl.plugins.mcts.noise.gaussian import GaussianNoise

def test_puct_selection():
    plugin = PUCTSelection()
    cfg = OmegaConf.create({"c_puct": 2.0})
    plugin.configure(cfg)

    children = [
        {"action": "a", "visit_count": 10, "value_sum": 5.0, "prior_prob": 0.5},
        {"action": "b", "visit_count": 0, "value_sum": 0.0, "prior_prob": 0.3},
        {"action": "c", "visit_count": 2, "value_sum": -1.0, "prior_prob": 0.2},
    ]

    ctx = Context(
        state=None,
        model=None,
        step=0,
        extra={"parent_visits": 13, "children": children}
    )

    result = plugin.execute(ctx)
    assert result.value in ["a", "b", "c"]

    metrics = plugin.metrics()
    assert metrics["selection.formula"] == "puct"
    assert metrics["selection.c_puct"] == 2.0
    assert metrics["selection.score_range"] >= 0.0

def test_dirichlet_noise():
    plugin = DirichletNoise()
    cfg = OmegaConf.create({"alpha": 0.3, "epsilon": 0.25})
    plugin.configure(cfg)

    prior = np.array([0.5, 0.3, 0.2])
    ctx = Context(
        state=None,
        model=None,
        step=0,
        extra={"prior": prior}
    )

    res = plugin.execute(ctx)
    noisy = res.value

    assert noisy.shape == prior.shape
    assert np.isclose(noisy.sum(), 1.0)

    metrics = plugin.metrics()
    assert metrics["noise.type"] == "dirichlet"
    assert metrics["noise.applied"] == 1


    ctx_empty = Context(
        state=None,
        model=None,
        step=0,
        extra={"prior": np.array([])}
    )
    res_empty = plugin.execute(ctx_empty)
    assert len(res_empty.value) == 0

def test_gaussian_noise():
    plugin = GaussianNoise()
    cfg = OmegaConf.create({"sigma": 0.1, "epsilon": 0.25})
    plugin.configure(cfg)

    prior = np.array([0.5, 0.3, 0.2])
    ctx = Context(
        state=None,
        model=None,
        step=0,
        extra={"prior": prior}
    )

    res = plugin.execute(ctx)
    noisy = res.value

    assert noisy.shape == prior.shape
    assert np.isclose(noisy.sum(), 1.0)

    metrics = plugin.metrics()
    assert metrics["noise.type"] == "gaussian"


    ctx_empty = Context(
        state=None,
        model=None,
        step=0,
        extra={"prior": np.array([])}
    )
    res_empty = plugin.execute(ctx_empty)
    assert len(res_empty.value) == 0
