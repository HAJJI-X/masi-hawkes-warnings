"""Scoring and test code used by the paper."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_hybrid_robust as A  # noqa: E402
import backtest_derisk as B  # noqa: E402


def test_murphy_identity_is_exact_when_bins_hold_one_forecast_value():
    rng = np.random.default_rng(0)
    p = np.repeat(np.linspace(0.02, 0.4, 10), 50)
    y = (rng.random(len(p)) < p).astype(float)
    m = A.murphy(p, y, bins=10)
    assert m["residual"] == pytest.approx(0.0, abs=1e-12)
    assert np.mean((p - y) ** 2) == pytest.approx(m["reliability"] - m["resolution"] + m["uncertainty"])


def test_ece_is_zero_when_each_bin_matches_its_event_rate():
    p = np.repeat([0.1, 0.5], 10)
    y = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5, dtype=float)
    err, _ = A.ece(p, y, bins=2)
    assert err == pytest.approx(0.0)


def test_pr_auc_is_one_for_a_perfect_ranking_and_lower_otherwise():
    y = np.array([1, 1, 0, 0, 0], dtype=float)
    assert A.pr_auc(np.array([0.9, 0.8, 0.3, 0.2, 0.1]), y) == pytest.approx(1.0)
    assert A.pr_auc(np.array([0.1, 0.2, 0.3, 0.8, 0.9]), y) < 0.5


def test_top_share_hit():
    p = np.arange(10, dtype=float)
    y = np.zeros(10)
    y[[9, 8]] = 1
    assert A.top_share_hit(p, y, share=0.2) == pytest.approx(1.0)


def test_holm_matches_hand_computation():
    adj = A.holm(np.array([0.01, 0.04, 0.03]))
    # sorted 0.01, 0.03, 0.04 -> 0.03, 0.06, 0.06 (monotone)
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_exposure_rule_is_causal():
    rng = np.random.default_rng(1)
    p = rng.random(400)
    e = B.exposure(p)
    q = p.copy()
    q[300:] = 1.0  # change only the future
    assert np.array_equal(B.exposure(q)[:300], e[:300])
    assert e[:20].all()  # too little history: stay in


def test_stats_on_a_known_path():
    r = np.log(np.array([1.1, 1 / 1.1]))
    s = B.stats(r)
    assert s["total_return"] == pytest.approx(0.0, abs=1e-12)
    assert s["max_drawdown"] == pytest.approx(1 / 1.1 - 1)
    # a switch costs once when the rule steps out and once when it steps back in
    assert B.stats(r, np.array([0.0, 1.0]), cost=0.001)["switches"] == 2
