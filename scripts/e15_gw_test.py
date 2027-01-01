#!/usr/bin/env python3
"""E15: conditional predictive ability test of Giacomini and White (2006) on daily Brier differences.

d_t = Brier(A) - Brier(B). Instruments h_t = (1, stress_t), with stress_t = 1 when the root mean square of
the 20 returns up to t-1 is above its training median (known before day t). The statistic
n * Zbar' Omega^-1 Zbar with Z_t = h_t d_t and Newey West Omega is chi square with 2 degrees of freedom
under equal conditional accuracy. Also reported: mean d on calm and on stress days.
Holm per series over the four pairs and both cuts.

Usage: e15_gw_test.py --window main|w2|e14|e13 -> results/E15_GW_<WINDOW>.md and e15_gw_<window>.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from data.returns import load_log_returns  # noqa: E402
from pooled_test import DIRS, EPS, RES, forecast, holm  # noqa: E402

PAIRS = [("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("NH_L_ens", "GARCH_t"), ("TH_L_ens", "GARCH_t")]


def stress_dummy(run):
    meta = json.loads((run / "meta.json").read_text())
    df = load_log_returns(ROOT / meta["returns"])
    if meta.get("end_date"):
        df = df[df["date"] < meta["end_date"]].reset_index(drop=True)
    dates = np.load(run / "raw" / "dates.npy")
    assert len(df) == len(dates) and df["date"].dt.strftime("%Y-%m-%d").iloc[-1] == dates[-1]
    r = df["log_ret"].to_numpy(dtype=float)
    rms = np.sqrt(np.convolve(r ** 2, np.ones(20) / 20, mode="full")[: len(r)])
    vol = np.full(len(r), np.nan)
    vol[21:] = rms[20:-1]  # vol[t] uses r[t-20..t-1]
    te = meta["train_end"]
    med = np.nanmedian(vol[:te])
    return (vol[te:] > med).astype(float), te


def gw_test(d, h):
    n = len(d)
    Z = h * d[:, None]
    zbar = Z.mean(0)
    Zc = Z - zbar
    lag = int(math.floor(n ** (1 / 3)))
    om = Zc.T @ Zc / n
    for k in range(1, lag + 1):
        g = Zc[k:].T @ Zc[:-k] / n
        om += (1 - k / (lag + 1)) * (g + g.T)
    stat = float(n * zbar @ np.linalg.solve(om, zbar))
    return stat, float(chi2.sf(stat, h.shape[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=list(DIRS))
    args = ap.parse_args()
    rows = []
    for s, dname in DIRS[args.window].items():
        run = RES / dname
        if not (run / "meta.json").exists():
            continue
        stress, te = stress_dummy(run)
        raw = run / "raw"
        srows = []
        for tag in ("tau0.05", "tau0.10"):
            y = np.load(raw / f"{tag}_y.npy")[te:]
            for A, B in PAIRS:
                pa, pb = forecast(raw, tag, A), forecast(raw, tag, B)
                if pa is None or pb is None:
                    continue
                d = (np.clip(pa[te:], EPS, 1 - EPS) - y) ** 2 - (np.clip(pb[te:], EPS, 1 - EPS) - y) ** 2
                stat, p = gw_test(d, np.column_stack([np.ones_like(d), stress]))
                srows.append({"series": s, "tau": tag, "A": A, "B": B, "n": int(len(d)),
                              "stress_share": float(stress.mean()), "gw_stat": stat, "p": p,
                              "mean_d_calm": float(d[stress == 0].mean()), "mean_d_stress": float(d[stress == 1].mean())})
        for r, q in zip(srows, holm(np.array([r["p"] for r in srows]))):
            r["p_holm"] = float(q)
        rows += srows

    md = [f"# E15 Giacomini White conditional test ({args.window})", "",
          "d = Brier(A) - Brier(B), negative favours A. Instruments: constant and stress dummy. x1000 for d.", "",
          "## Count of series with Holm p < 0.05", "", "| cut | A vs B | significant | A better on stress days | series |",
          "|---|---|---:|---:|---:|"]
    for tag in ("tau0.05", "tau0.10"):
        for A, B in PAIRS:
            rr = [r for r in rows if r["tau"] == tag and r["A"] == A and r["B"] == B]
            md.append(f"| {tag} | {A} vs {B} | {sum(r['p_holm'] < 0.05 for r in rr)} | "
                      f"{sum(r['mean_d_stress'] < 0 for r in rr)} | {len(rr)} |")
    md += ["", "## Per series", "", "| series | cut | A vs B | stress share | GW | p | Holm | d calm | d stress |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {r['series']} | {r['tau']} | {r['A']} vs {r['B']} | {r['stress_share']:.2f} | {r['gw_stat']:.2f} | "
           f"{r['p']:.3f} | {r['p_holm']:.3f} | {1000 * r['mean_d_calm']:+.3f} | {1000 * r['mean_d_stress']:+.3f} |"
           for r in rows]
    (RES / f"e15_gw_{args.window}.json").write_text(json.dumps(rows, indent=1))
    (RES / f"E15_GW_{args.window.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:16]))


if __name__ == "__main__":
    main()
