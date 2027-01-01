#!/usr/bin/env python3
"""Diebold-Mariano test with HAC variance, shared by the analysis scripts.

Run as a script, it scores a two tail POT forecasts.csv and writes dm_tests.json next to it.
Loss differential d_t = loss(A) - loss(B); negative mean favors A.
HAC variance with a Bartlett kernel, lag = floor(n^(1/3)).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

PAIRS = [
    ("diagonal_2t_pot_daily", "iid_pot_daily"),
    ("diagonal_2t_pot_daily", "garch_evt"),
    ("diagonal_2t_pot_daily", "garch_fhs"),
    ("loss_only_pot_daily", "garch_evt"),
    ("garch_evt", "iid_pot_daily"),
]


def dm_test(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    n = len(d)
    lag = int(math.floor(n ** (1.0 / 3.0)))
    dc = d - d.mean()
    var = float(np.dot(dc, dc) / n)
    for k in range(1, lag + 1):
        gk = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    se = math.sqrt(max(var, 1e-300) / n)
    stat = float(d.mean() / se)
    return {"n": n, "lag": lag, "mean_diff": float(d.mean()), "dm_stat": stat,
            "p_two_sided": float(2.0 * (1.0 - norm.cdf(abs(stat))))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    df = pd.read_csv(args.run_dir / "forecasts.csv")
    wide = {m: g.sort_values("t").reset_index(drop=True) for m, g in df.groupby("model_id")}
    out = {"note": "d = loss(A) - loss(B); negative favors A", "pairs": []}
    for a, b in PAIRS:
        if a not in wide or b not in wide:
            continue
        A, B = wide[a], wide[b]
        assert (A["t"].values == B["t"].values).all()
        y = A["y_loss"].to_numpy(float)
        pa = np.clip(A["p_loss"].to_numpy(float), 1e-12, 1 - 1e-12)
        pb = np.clip(B["p_loss"].to_numpy(float), 1e-12, 1 - 1e-12)
        brier = (pa - y) ** 2 - (pb - y) ** 2
        logs = -(y * np.log(pa) + (1 - y) * np.log(1 - pa)) + (y * np.log(pb) + (1 - y) * np.log(1 - pb))
        out["pairs"].append({"A": a, "B": b, "brier": dm_test(brier), "log": dm_test(logs)})
    (args.run_dir / "dm_tests.json").write_text(json.dumps(out, indent=2))
    for p in out["pairs"]:
        print(f"{p['A']} vs {p['B']}: Brier diff {p['brier']['mean_diff']:+.5f} p={p['brier']['p_two_sided']:.3f} | "
              f"log diff {p['log']['mean_diff']:+.5f} p={p['log']['p_two_sided']:.3f}")


if __name__ == "__main__":
    main()
