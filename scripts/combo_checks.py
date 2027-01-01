#!/usr/bin/env python3
"""E17 checks, post hoc: is the combination gain more than averaging any two forecasts, and is it calibrated?

1. Controls. 0.5 GARCH_t + 0.5 X for X in GJR_t, LOGIT, LGBM, RATE and H1_ens, scored against GARCH_t with the
   same pooled HAC DM test as combo_test.py. If these win as often as the neural combinations, the E17 gain is
   plain averaging, not information from the networks.
2. Calibration. Ranjan and Gneiting (2010) show a linear pool of calibrated forecasts is underconfident.
   For GARCH_t, each network and each combination: logistic calibration slope b and intercept a from
   y ~ a + b logit(p) (b > 1 means underconfident), ECE and the reliability term, stacked over series.

Usage: combo_checks.py --window main|w2|e14|e13 -> results/COMBO_CHECKS_<WINDOW>.md and .json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_hybrid_robust import ece, murphy  # noqa: E402
from dm_tests_2t import dm_test  # noqa: E402
from pooled_test import DIRS, EPS, RES, forecast, holm  # noqa: E402

NETS = ["N_ens", "NH_L_ens", "T_ens", "TH_L_ens"]
CONTROLS = ["GJR_t", "LOGIT", "LGBM", "RATE", "H1_ens"]


def calib_slope(p, y, iters=50):
    """Logistic recalibration y ~ a + b logit(p) by Newton steps. Returns a, b and the standard error of b."""
    p = np.clip(p, EPS, 1 - EPS)
    X = np.column_stack([np.ones_like(p), np.log(p / (1 - p))])
    w = np.array([0.0, 1.0])
    for _ in range(iters):
        q = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (q * (1 - q))[:, None])
        step = np.linalg.solve(H, X.T @ (y - q))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    q = 1 / (1 + np.exp(-X @ w))
    cov = np.linalg.inv(X.T @ (X * (q * (1 - q))[:, None]))
    return float(w[0]), float(w[1]), float(np.sqrt(cov[1, 1]))


def load(window, tag):
    per = {}
    for s, d in DIRS[window].items():
        run = RES / d
        if not (run / "meta.json").exists():
            continue
        te = json.loads((run / "meta.json").read_text())["train_end"]
        raw = run / "raw"
        f = {"y": np.load(raw / f"{tag}_y.npy")[te:], "dates": np.load(raw / "dates.npy")[te:]}
        for m in ["GARCH_t"] + NETS + CONTROLS:
            p = forecast(raw, tag, m)
            if p is not None:
                f[m] = np.clip(p[te:], EPS, 1 - EPS)
        per[s] = f
    return per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=list(DIRS))
    args = ap.parse_args()
    out = {"pooled": [], "calibration": []}
    for tag in ("tau0.05", "tau0.10"):
        per = load(args.window, tag)
        shared = sorted(set.intersection(*[set(v["dates"].tolist()) for v in per.values()]))
        rows = []
        for x in NETS + CONTROLS:
            diffs = []
            for v in per.values():
                if x not in v:
                    break
                c = 0.5 * v["GARCH_t"] + 0.5 * v[x]
                d = (c - v["y"]) ** 2 - (v["GARCH_t"] - v["y"]) ** 2
                idx = {k: i for i, k in enumerate(v["dates"].tolist())}
                diffs.append(d[[idx[k] for k in shared]])
            else:
                t = dm_test(np.mean(diffs, axis=0))
                rows.append({"tau": tag, "partner": x, "kind": "network" if x in NETS else "control",
                             "n_series": len(diffs), "n_days": len(shared), "mean_diff": t["mean_diff"],
                             "p": t["p_two_sided"], "series_favour_combo": int(sum(z.mean() < 0 for z in diffs))})
        out["pooled"] += rows

        for name in ["GARCH_t"] + NETS + [f"combo_{a}" for a in NETS] + ["combo_LGBM"]:
            ps, ys = [], []
            for v in per.values():
                if name.startswith("combo_"):
                    part = name[6:]
                    if part not in v:
                        continue
                    ps.append(0.5 * v["GARCH_t"] + 0.5 * v[part])
                elif name in v:
                    ps.append(v[name])
                else:
                    continue
                ys.append(v["y"])
            if not ps:
                continue
            p, y = np.concatenate(ps), np.concatenate(ys)
            a, b, se = calib_slope(p, y)
            e, _ = ece(p, y)
            out["calibration"].append({"tau": tag, "model": name, "n": int(len(p)), "mean_p": float(p.mean()),
                                       "event_rate": float(y.mean()), "slope": b, "slope_se": se, "intercept": a,
                                       "ece": e, "reliability": murphy(p, y)["reliability"],
                                       "series_slope_above_1": int(sum(calib_slope(q, z)[1] > 1
                                                                       for q, z in zip(ps, ys))),
                                       "n_series": len(ps)})

    # One Holm family over every partner and both cuts of the design.
    for r, q in zip(out["pooled"], holm(np.array([r["p"] for r in out["pooled"]]))):
        r["p_holm"] = float(q)

    md = [f"# E17 checks ({args.window}), post hoc", "",
          "Pooled DM of 0.5 GARCH_t + 0.5 partner against GARCH_t. Negative diff favours the combination. "
          "Holm over all partners and both cuts. Brier x1000.", "",
          "| cut | partner | kind | diff | p | Holm | combo lower on |", "|---|---|---|---:|---:|---:|---:|"]
    md += [f"| {r['tau']} | {r['partner']} | {r['kind']} | {1000 * r['mean_diff']:+.3f} | {r['p']:.3f} | "
           f"{r['p_holm']:.3f} | {r['series_favour_combo']} of {r['n_series']} |" for r in out["pooled"]]
    md += ["", "Calibration stacked over series. Slope above 1 means underconfident (too close to the base rate).", "",
           "| cut | model | mean p | rate | slope (se) | intercept | ECE | reliability x1000 | series slope > 1 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {r['tau']} | {r['model']} | {r['mean_p']:.4f} | {r['event_rate']:.4f} | {r['slope']:.2f} "
           f"({r['slope_se']:.2f}) | {r['intercept']:+.2f} | {r['ece']:.4f} | {1000 * r['reliability']:.3f} | "
           f"{r['series_slope_above_1']} of {r['n_series']} |" for r in out["calibration"]]
    (RES / f"combo_checks_{args.window}.json").write_text(json.dumps(out, indent=1))
    (RES / f"COMBO_CHECKS_{args.window.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
