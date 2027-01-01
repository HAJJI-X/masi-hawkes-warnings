#!/usr/bin/env python3
"""E18 (post hoc): two extra baselines.

ARLOGIT: autoregressive logit for the exceedance probability, in the spirit of Taylor and Yu (2016):
    z_t = w0 + b z_(t-1) + g_neg |r_(t-1)| 1{r_(t-1) < 0} + g_pos |r_(t-1)| 1{r_(t-1) >= 0} + g_y y_(t-1)
    p_t = 1 / (1 + exp(-z_t))
  fit by maximum likelihood on the training window, refit every 63 sessions like every other model.
GARCH_rc: GARCH_t recalibrated by a logistic map a + c logit(p). At each refit GARCH is fitted on the first 80%
  of the training window, its parameters are held fixed to issue one step ahead probabilities on the last
  20%, and the map is fitted on those out of sample probabilities. The map is then applied to the saved GARCH_t test forecasts.
  It answers whether the E17 averaging gain is only a fix of GARCH overconfidence.

Both read the run directory written by run_hybrid_robust.py, rebuild the labels exactly as it did,
and write raw/<tag>_ARLOGIT.npy and raw/<tag>_GARCH_rc.npy. Nothing else in the directory changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.returns import load_log_returns, mirrored_thresholds, two_tail_labels  # noqa: E402

STEP = 63
EPS = 1e-6


def rebuild(run: Path):
    """Returns r, y_L, per day loss cut, train_end exactly as run_hybrid_robust.py built them."""
    meta = json.loads((run / "meta.json").read_text())
    src = meta["returns"]
    # older run files store an absolute path; keep only the part inside the repo
    if "cse-hawkes/" in src:
        src = src.split("cse-hawkes/", 1)[1]
    df = load_log_returns(ROOT / src)
    if meta.get("end_date"):
        df = df[df["date"] < meta["end_date"]].reset_index(drop=True)
    r = df["log_ret"].to_numpy(dtype=float)
    n, te = len(r), meta["train_end"]
    assert n == meta["n"], (run, n, meta["n"])
    out = {}
    for tag in meta["taus"]:
        tau = float(tag[3:])
        if meta.get("event") == "vol":
            s_prev = np.full(n, np.nan)
            for t in range(20, n):
                s_prev[t] = np.sqrt(np.mean(r[t - 20:t] ** 2))
            z = r / s_prev
            ok = np.isfinite(z[:te])
            c_L, c_R = mirrored_thresholds(z[:te][ok], tail_share=tau)
            y_L, _ = two_tail_labels(np.nan_to_num(z, nan=0.0), c_L, c_R)
            cut = np.nan_to_num(c_L * s_prev, nan=np.inf)
        else:
            u_L, u_R = mirrored_thresholds(r[:te], tail_share=tau)
            y_L, _ = two_tail_labels(r, u_L, u_R)
            cut = np.full(n, u_L)
        saved = np.load(run / "raw" / f"{tag}_y.npy")
        assert np.array_equal(saved, y_L), f"labels differ in {run} {tag}"
        out[tag] = (y_L.astype(float), cut)
    return r, out, te, n


def arlogit_path(w, x_neg, x_pos, y_lag, z0):
    """z_t for every day from the recursion; the inputs are already lagged by one day."""
    w0, b_raw, gn, gp, gy = w
    b = 0.999 * np.tanh(b_raw)
    u = w0 + gn * x_neg + gp * x_pos + gy * y_lag
    z, _ = lfilter([1.0], [1.0, -b], u, zi=[b * z0])
    return z


def arlogit_probs(r, y, test_start, n):
    a = np.abs(r)
    sd = a[:test_start].std() + 1e-12
    x_neg = np.r_[0.0, (a * (r < 0))[:-1]] / sd
    x_pos = np.r_[0.0, (a * (r >= 0))[:-1]] / sd
    y_lag = np.r_[0.0, y[:-1]]
    p = np.full(n, np.nan)
    w_prev = None
    for o in range(test_start, n, STEP):
        rows = np.arange(61, o)
        z0 = logit(np.clip(y[:o].mean(), 0.01, 0.99))

        def nll(w):
            z = arlogit_path(w, x_neg[:o], x_pos[:o], y_lag[:o], z0)[rows]
            return float(np.sum(np.logaddexp(0.0, z) - y[rows] * z))

        starts = [np.array([z0 * 0.5, 0.5, 0.2, 0.0, 0.2]), np.array([z0, 0.0, 0.0, 0.0, 0.0])]
        if w_prev is not None:
            starts.append(w_prev)
        best = min((minimize(nll, s, method="L-BFGS-B") for s in starts), key=lambda f: f.fun)
        w_prev = best.x
        end = min(o + STEP, n)
        z = arlogit_path(best.x, x_neg[:end], x_pos[:end], y_lag[:end], z0)
        p[o:end] = expit(z[o:end])
    return p


def garch_recal_probs(r, y, cut, test_start, n, p_garch):
    """Logistic recalibration of the saved GARCH_t forecasts. The map is fitted on out of sample
    probabilities: GARCH is fitted on the first 80% of each training window and filtered forward with
    fixed parameters over the last 20%, so sigma_t uses returns up to t-1 only."""
    from arch import arch_model

    p = np.full(n, np.nan)
    yy = r * 100.0
    for o in range(test_start, n, STEP):
        end = min(o + STEP, n)
        rows = np.arange(61, o)
        v = int(rows[int(len(rows) * 0.8)])
        fit = arch_model(yy[:v], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        filt = arch_model(yy[:o], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fix(fit.params)
        sig = np.asarray(filt.conditional_volatility)
        mu, nu = float(fit.params["mu"]), float(fit.params["nu"])
        zc = (-cut[:o] * 100.0 - mu) / sig
        p_out = filt.model.distribution.cdf(zc, np.asarray([nu]))
        val = np.arange(v, o)
        ok = val[np.isfinite(p_out[val])]
        X = logit(np.clip(p_out[ok], EPS, 1 - EPS))
        yv = y[ok]

        def nll(w):
            zz = w[0] + w[1] * X
            return float(np.sum(np.logaddexp(0.0, zz) - yv * zz))

        w = minimize(nll, np.array([0.0, 1.0]), method="L-BFGS-B").x
        blk = logit(np.clip(p_garch[o:end], EPS, 1 - EPS))
        p[o:end] = expit(w[0] + w[1] * blk)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    args = ap.parse_args()
    for run in args.run_dirs:
        r, labels, te, n = rebuild(run)
        for tag, (y, cut) in labels.items():
            raw = run / "raw"
            f1, f2 = raw / f"{tag}_ARLOGIT.npy", raw / f"{tag}_GARCH_rc.npy"
            if not f1.exists():
                np.save(f1, arlogit_probs(r, y, te, n))
            if not f2.exists():
                np.save(f2, garch_recal_probs(r, y, cut, te, n, np.load(raw / f"{tag}_GARCH_t.npy")))
            print(f"{run.name} {tag} done", flush=True)


if __name__ == "__main__":
    main()
