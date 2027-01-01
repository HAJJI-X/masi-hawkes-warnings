"""Hybrid neural model: training must target the event rate and the kernel must be learnable."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from models.hybrid_neural import (  # noqa: E402
    HybridConfig,
    event_states,
    event_states_torch,
    fit_predict_hybrid,
)


def test_torch_event_states_match_numpy():
    rng = np.random.default_rng(0)
    yl = (rng.random(400) < 0.08).astype(float)
    yr = (rng.random(400) < 0.08).astype(float)
    s_l, _ = event_states(yl, yr, half_life=7.0)
    s_t = event_states_torch(torch.from_numpy(yl), torch.tensor(7.0, dtype=torch.float64))
    assert np.allclose(s_t.numpy(), s_l, atol=1e-9)


def test_half_life_gets_gradient():
    y = torch.from_numpy((np.arange(200) % 17 == 0).astype(float))
    h = torch.tensor(10.0, dtype=torch.float64, requires_grad=True)
    event_states_torch(y, h).sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad) and h.grad.abs() > 0


def _toy_returns(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    return rng.standard_t(5, size=n) * 0.01


def test_constant_background_learns_train_rate():
    r = _toy_returns()
    u = -np.quantile(r[:1000], 0.05)
    y_l = (-r > u).astype(float)
    y_r = (r > -np.quantile(-r[:1000], 0.05)).astype(float)
    cfg = HybridConfig(backbone="scalar", use_kernel=False, epochs=300, lr=0.05, val_frac=0.0)
    fit = fit_predict_hybrid(r, y_l, y_r, train_end=1000, test_start=0, cfg=cfg)
    idx = fit["test_idx"]
    train_rate = y_l[idx[idx < 1000]].mean()
    mean_p = fit["p"][idx < 1000].mean()
    # guards against a NaN loss pushing this toward zero
    assert mean_p == pytest.approx(train_rate, rel=0.15)


def test_kernel_parameters_move_from_init():
    r = _toy_returns(seed=5)
    u = -np.quantile(r[:1000], 0.05)
    y_l = (-r > u).astype(float)
    y_r = np.zeros_like(y_l)
    cfg = HybridConfig(backbone="scalar", use_kernel=True, epochs=300, val_frac=0.0)
    fit = fit_predict_hybrid(r, y_l, y_r, train_end=1000, test_start=1000, cfg=cfg)
    assert abs(fit["half_life"] - 10.0) > 0.5 or abs(fit["A_L"] - 0.95 / (1 + np.exp(3.0))) > 0.01


def test_fixed_half_life_stays_at_init():
    r = _toy_returns(seed=5)
    u = -np.quantile(r[:1000], 0.05)
    y_l = (-r > u).astype(float)
    cfg = HybridConfig(backbone="scalar", use_kernel=True, epochs=200, val_frac=0.0, learn_half_life=False)
    fit = fit_predict_hybrid(r, y_l, np.zeros_like(y_l), train_end=1000, test_start=1000, cfg=cfg)
    assert fit["half_life"] == pytest.approx(10.0, abs=1e-4)


def test_transformer_background_gives_valid_probabilities():
    r = _toy_returns(seed=7)
    u = -np.quantile(r[:1000], 0.05)
    y_l = (-r > u).astype(float)
    cfg = HybridConfig(backbone="transformer", use_kernel=True, epochs=50, patience=10)
    fit = fit_predict_hybrid(r, y_l, np.zeros_like(y_l), train_end=1000, test_start=1000, cfg=cfg)
    p = fit["p"]
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    # the bias init should start the model near the training event rate
    assert 0.2 * y_l[:1000].mean() < p.mean() < 5 * y_l[:1000].mean()
