#!/usr/bin/env python3
"""E7: a simple de-risking check for each warning signal.

Hold the series. Stay out on day t when p_t is above the 80th percentile of the
p values of the previous 252 test days (at least 20 needed, otherwise stay in).
p_t is known at the close of t-1, so the rule is causal.
Reported without costs and with 10 bp per switch. Rolling forecasts, tau 0.05 and 0.10.
A placebo gives the spread of 2,000 random rules that stay out on the same number of days,
so a signal only counts if it beats most of them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["N", "NH_L", "NH_LR", "T", "TH_L", "H1"]
BENCH = ["GARCH_t", "GJR_t", "LGBM", "LOGIT"]
COST = 0.001


def exposure(p, window=252, q=0.80, min_hist=20):
    e = np.ones(len(p))
    for i in range(len(p)):
        hist = p[max(0, i - window) : i]
        if len(hist) >= min_hist and p[i] > np.quantile(hist, q):
            e[i] = 0.0
    return e


def stats(r_log, e=None, cost=0.0):
    if e is None:
        e = np.ones(len(r_log))
    simple = np.expm1(r_log) * e
    switches = np.abs(np.diff(np.concatenate([[1.0], e])))
    simple = simple - cost * switches
    wealth = np.cumprod(1.0 + simple)
    peak = np.maximum.accumulate(wealth)
    return {
        "total_return": float(wealth[-1] - 1.0),
        "ann_vol": float(simple.std(ddof=1) * np.sqrt(252)),
        "max_drawdown": float((wealth / peak - 1.0).min()),
        "sharpe": float(simple.mean() / simple.std(ddof=1) * np.sqrt(252)),
        "share_out": float(1.0 - e.mean()),
        "switches": int(switches.sum()),
    }


def placebo(r_log, share_out, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(r_log)
    k = int(round(share_out * n))
    sh, dd = [], []
    for _ in range(reps):
        e = np.ones(n)
        e[rng.choice(n, size=k, replace=False)] = 0.0
        s = stats(r_log, e)
        sh.append(s["sharpe"])
        dd.append(s["max_drawdown"])
    return np.asarray(sh), np.asarray(dd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--returns", type=Path, required=True)
    args = ap.parse_args()
    import pandas as pd

    raw = args.run_dir / "raw"
    meta = json.loads((args.run_dir / "meta.json").read_text())
    te = meta["train_end"]
    df = pd.read_csv(args.returns)
    if meta.get("end_date"):
        df = df[pd.to_datetime(df.iloc[:, 0]) < meta["end_date"]]
    r = df.iloc[:, 1].to_numpy(float)
    assert len(r) == meta["n"], "returns file does not match the run"
    out, md = {}, ["# E7 de-risking check", ""]
    for tag in meta["taus"]:
        sig = {}
        for a in ARMS:
            fs = sorted(raw.glob(f"{tag}_rolling_{a}_s*.npz"))
            if fs:
                sig[a + "_ens"] = np.mean([np.load(f)["p"] for f in fs], axis=0)
        for b in BENCH:
            f = raw / f"{tag}_{b}.npy"
            if f.exists():
                sig[b] = np.load(f)
        rt = r[te:]
        res = {"buy_and_hold": stats(rt)}
        for k, p in sig.items():
            e = exposure(p[te:])
            res[k] = stats(rt, e)
            sh, dd = placebo(rt, res[k]["share_out"])
            # share of random rules this signal beats (higher is better for both)
            res[k]["placebo_sharpe_beaten"] = float(np.mean(sh < res[k]["sharpe"]))
            res[k]["placebo_drawdown_beaten"] = float(np.mean(dd < res[k]["max_drawdown"]))
            res[k + "_cost10bp"] = stats(rt, e, COST)
        out[tag] = res
        md += [f"## {tag}", "", "| Signal | Total return | Ann vol | Max drawdown | Sharpe | Days out | Switches | Beats random Sharpe | Beats random drawdown |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, v in res.items():
            md.append(f"| {k} | {v['total_return']:.3f} | {v['ann_vol']:.3f} | {v['max_drawdown']:.3f} | "
                      f"{v['sharpe']:.2f} | {v['share_out']:.2f} | {v['switches']} | "
                      f"{v.get('placebo_sharpe_beaten', float('nan')):.2f} | {v.get('placebo_drawdown_beaten', float('nan')):.2f} |")
        md.append("")
    (args.run_dir / "derisk.json").write_text(json.dumps(out, indent=2))
    (args.run_dir / "DERISK.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
