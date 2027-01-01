#!/usr/bin/env python3
"""Main runs for the paper: every neural arm and baseline on one return series.

  * ten seeds per neural arm, so seed noise can be averaged out
  * rolling refits every 63 sessions for every arm, like GARCH-t
  * a second tail share (tau = 0.10) with more events
  * a Transformer background as a second neural design
  * baselines: training event rate, logistic, LightGBM, GARCH-t, GJR GARCH-t
  * any return series, so the five stocks run under the same protocol

Settings follow PROTOCOL.md.

Each fit is saved as its own npz so the job can be stopped and resumed.
Scores, DM tests and calibration are computed later by analyze_hybrid_robust.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.returns import load_log_returns, mirrored_thresholds, two_tail_labels  # noqa: E402
from models.hybrid_neural import (  # noqa: E402
    HybridConfig,
    build_channels,
    build_summaries,
    fit_predict_hybrid,
)

ARMS = {
    # name: (backbone, use_kernel, loss_only_kernel)
    "N": ("gru", False, True),
    "NH_L": ("gru", True, True),
    "NH_LR": ("gru", True, False),
    "H1": ("scalar", True, True),
    "T": ("transformer", False, True),
    "TH_L": ("transformer", True, True),
}
STEP = 63


def _garch_module():
    spec = importlib.util.spec_from_file_location("run_hybrid", ROOT / "scripts" / "run_hybrid.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VARIANT = {}  # ablation overrides of HybridConfig, set from the command line


def _fit(r, y_L, y_R, train_end, arm, seed, device):
    backbone, use_k, loss_only = ARMS[arm]
    # The scalar arm converges slowly but steadily, so it gets no patience.
    cfg = HybridConfig(
        backbone=backbone,
        use_kernel=use_k,
        loss_only_kernel=loss_only,
        epochs=1500,
        patience=None if backbone == "scalar" else 300,
        device=device,
        seed=seed,
        **VARIANT,
    )
    fit = fit_predict_hybrid(r, y_L, y_R, train_end=train_end, test_start=train_end, cfg=cfg)
    return fit


def _logit_probs(r, y_L, test_start, n):
    """Logistic regression on the same trailing summaries, refit every STEP sessions."""
    from scipy.optimize import minimize
    from scipy.special import expit

    def fit_logit(X, y, lam=1.0):
        # ridge penalty on slopes only, same scale as sklearn C = 1 / lam
        Xb = np.column_stack([np.ones(len(X)), X])

        def f(w):
            z = Xb @ w
            nll = np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * np.sum(w[1:] ** 2)
            g = Xb.T @ (expit(z) - y)
            g[1:] += lam * w[1:]
            return nll, g

        return minimize(f, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B").x

    ch = build_channels(r)
    sm = build_summaries(r)
    # features known after close t-1: r, |r|, log vol20, sum5, sum20, rms60
    X = np.column_stack([ch, sm])
    p = np.full(n, np.nan)
    for o in range(test_start, n, STEP):
        rows = np.arange(61, o)
        Xt, yt = X[rows - 1], y_L[rows]
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-12
        w = fit_logit((Xt - mu) / sd, yt)
        blk = np.arange(o, min(o + STEP, n))
        p[blk] = expit(w[0] + ((X[blk - 1] - mu) / sd) @ w[1:])
    return p


def _vol_probs(r, u_L, test_start, n, vol):
    """Same target P(r_t <= -u_L) from a Student t volatility model.

    u_L is a number, or an array with one cut per day (volatility relative events, E14).
    Parameters are refit every STEP sessions on an expanding window. Inside a block
    they stay fixed, and the conditional volatility of day t uses returns up to t-1.
    """
    from arch import arch_model

    o_order = 1 if vol == "GJR" else 0
    p = np.full(n, np.nan)
    y = r * 100.0
    for o in range(test_start, n, STEP):
        end = min(o + STEP, n)
        try:
            fit = arch_model(y[:o], mean="Constant", vol="GARCH", p=1, o=o_order, q=1, dist="t").fit(disp="off")
            fixed = arch_model(y[:end], mean="Constant", vol="GARCH", p=1, o=o_order, q=1, dist="t").fix(fit.params)
            sig = np.asarray(fixed.conditional_volatility)[o:end]
            mu, nu = float(fit.params["mu"]), float(fit.params["nu"])
            cut = u_L[o:end] if np.ndim(u_L) else u_L
            z = (-cut * 100.0 - mu) / sig
            p[o:end] = fixed.model.distribution.cdf(z, np.asarray([nu]))
        except Exception:
            past = r[:o] <= -(u_L[:o] if np.ndim(u_L) else u_L)
            p[o:end] = np.mean(past)
    return p


def _lgbm_probs(r, y_L, test_start, n):
    """LightGBM on the six summaries plus 20 lagged returns, early stopping on the
    last 20% of each training window."""
    import lightgbm as lgb

    ch = build_channels(r)
    sm = build_summaries(r)
    lags = np.column_stack([np.roll(r, k) for k in range(20)])  # lag k of day t-1
    X = np.column_stack([ch, sm, lags])
    p = np.full(n, np.nan)
    params = dict(objective="binary", num_leaves=15, learning_rate=0.05, min_child_samples=20,
                  seed=0, deterministic=True, force_row_wise=True, num_threads=4, verbose=-1)
    for o in range(test_start, n, STEP):
        rows = np.arange(61, o)
        cut = int(len(rows) * 0.8)
        tr, va = rows[:cut], rows[cut:]
        dtr = lgb.Dataset(X[tr - 1], y_L[tr])
        dva = lgb.Dataset(X[va - 1], y_L[va], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        blk = np.arange(o, min(o + STEP, n))
        p[blk] = m.predict(X[blk - 1], num_iteration=m.best_iteration)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--returns",
        type=Path,
        default=ROOT / "data/raw/longer_masi/zenodo_21879963/masi_log_returns_candidate.csv",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "results/run")
    ap.add_argument("--taus", default="0.05,0.10")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--modes", default="fixed,rolling")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seq-len", type=int, default=None, help="ablation only")
    ap.add_argument("--hidden", type=int, default=None, help="ablation only")
    ap.add_argument("--fixed-half-life", action="store_true", help="ablation only")
    ap.add_argument("--test-start-date", default=None,
                    help="first test day (second window); default is the 70/30 split")
    ap.add_argument("--end-date", default=None, help="drop days on or after this date (second window)")
    ap.add_argument("--event", default="raw", choices=["raw", "vol"],
                    help="raw: r_t below a fixed cut; vol: r_t / s_(t-1) below a cut (E14)")
    args = ap.parse_args()
    if args.seq_len:
        VARIANT["seq_len"] = args.seq_len
    if args.hidden:
        VARIANT["hidden"] = args.hidden
    if args.fixed_half_life:
        VARIANT["learn_half_life"] = False
    arms = args.arms.split(",")

    df = load_log_returns(args.returns)
    if args.end_date:
        df = df[df["date"] < args.end_date].reset_index(drop=True)
    r = df["log_ret"].to_numpy(dtype=float)
    n = len(r)
    if args.test_start_date:
        train_end = int((df["date"] < args.test_start_date).sum())
    else:
        train_end = int(n * 0.70)
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    garch = _garch_module()

    np.save(raw / "dates.npy", df["date"].dt.strftime("%Y-%m-%d").to_numpy(dtype=str))
    rel = args.returns.resolve()
    rel = rel.relative_to(ROOT) if rel.is_relative_to(ROOT) else rel
    meta = {"returns": str(rel), "n": n, "train_end": train_end, "step": STEP, "taus": {},
            "arms": arms, "test_start_date": str(df["date"].iloc[train_end].date()), "variant": VARIANT,
            "end_date": args.end_date}
    meta["event"] = args.event
    if args.event == "vol":
        # s_(t-1): root mean square of the 20 returns up to t-1; undefined for the first 20 days
        s_prev = np.full(n, np.nan)
        for t in range(20, n):
            s_prev[t] = np.sqrt(np.mean(r[t - 20 : t] ** 2))
        z = r / s_prev
    for tau in [float(x) for x in args.taus.split(",")]:
        tag = f"tau{tau:.2f}"
        if args.event == "vol":
            ok = np.isfinite(z[:train_end])
            c_L, c_R = mirrored_thresholds(z[:train_end][ok], tail_share=tau)
            zz = np.nan_to_num(z, nan=0.0)
            y_L, y_R = two_tail_labels(zz, c_L, c_R)
            cut = np.nan_to_num(c_L * s_prev, nan=np.inf)  # loss cut in return units, per day
            u_L, u_R = c_L, c_R
        else:
            u_L, u_R = mirrored_thresholds(r[:train_end], tail_share=tau)
            y_L, y_R = two_tail_labels(r, u_L, u_R)
            cut = u_L
        meta["taus"][tag] = {"u_L": u_L, "u_R": u_R, "event_rate_test": float(y_L[train_end:].mean())}
        np.save(raw / f"{tag}_y.npy", y_L)

        # benchmarks, all refit every STEP sessions on an expanding window
        g = raw / f"{tag}_GARCH_t.npy"
        if not g.exists():
            if args.event == "vol":
                np.save(g, _vol_probs(r, cut, train_end, n, "GARCH"))
            else:
                np.save(g, garch._garch_probs(r, u_L, train_end, train_end, return_p=True)["p_full"])
        c = raw / f"{tag}_RATE.npy"
        if not c.exists():
            p = np.full(n, np.nan)
            for o in range(train_end, n, STEP):
                p[o : o + STEP] = y_L[:o].mean()
            np.save(c, p)
        lg = raw / f"{tag}_LOGIT.npy"
        if not lg.exists():
            np.save(lg, _logit_probs(r, y_L, train_end, n))
        gj = raw / f"{tag}_GJR_t.npy"
        if not gj.exists():
            np.save(gj, _vol_probs(r, cut, train_end, n, "GJR"))
        if args.event == "raw":
            # same code path with o = 0 must reproduce GARCH_t; this guards the GJR numbers
            chk = _vol_probs(r, u_L, train_end, n, "GARCH")
            gap = float(np.nanmax(np.abs(chk[train_end:] - np.load(g)[train_end:])))
            meta["taus"][tag]["garch_crosscheck_max_abs_gap"] = gap
            print(f"{tag} GARCH cross check max gap {gap:.2e}", flush=True)
        lb = raw / f"{tag}_LGBM.npy"
        if not lb.exists():
            np.save(lb, _lgbm_probs(r, y_L, train_end, n))

        for mode in args.modes.split(","):
            for arm in arms:
                # the scalar arm barely depends on the seed; three are enough
                seeds = range(3) if arm == "H1" else range(args.seeds)
                for seed in seeds:
                    f = raw / f"{tag}_{mode}_{arm}_s{seed}.npz"
                    if f.exists():
                        continue
                    t0 = time.time()
                    p = np.full(n, np.nan)
                    info = []
                    origins = [train_end] if mode == "fixed" else list(range(train_end, n, STEP))
                    # a short last block (fewer than 20 days) joins the block before it
                    if len(origins) > 1 and n - origins[-1] < 20:
                        origins.pop()
                    for k, o in enumerate(origins):
                        fit = _fit(r, y_L, y_R, o, arm, seed, args.device)
                        stop = n if k == len(origins) - 1 else origins[k + 1]
                        keep = (fit["test_idx"] >= o) & (fit["test_idx"] < stop)
                        p[fit["test_idx"][keep]] = fit["p"][keep]
                        info.append([o, fit["best_epoch"], fit["half_life"] or 0.0, fit["A_L"], fit["A_R"]])
                    np.savez(f, p=p, info=np.asarray(info, dtype=float))
                    print(f"{f.name} done in {time.time() - t0:.0f}s", flush=True)

    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
