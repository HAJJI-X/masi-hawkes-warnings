#!/usr/bin/env python3
"""E18 analysis (post hoc): the autoregressive logit and the recalibrated GARCH_t against the main models.

Per series and cut: DM tests on daily Brier and log losses, Holm over the six pairs below.
Pooled per design: daily Brier differences averaged over series on shared dates, same DM test,
Holm over the six pairs of the design and cut. Writes results/e18.json and E18.md.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dm_tests_2t import dm_test  # noqa: E402

RES = ROOT / "results"
EPS = 1e-6
DESIGNS = {
    "main": ["e1_e3_masi", "e8_ATW", "e8_BCP", "e8_BOA", "e8_CIH", "e8_ATL"],
    "w2": ["w2_MASI", "w2_ATW", "w2_BCP", "w2_BOA", "w2_CIH", "w2_ATL"],
    "e14": ["e14_MASI", "e14_ATW", "e14_BCP", "e14_BOA", "e14_CIH", "e14_ATL"],
    "e13": sorted(Path(p).name for p in glob.glob(str(RES / "e13_*")) if Path(p).is_dir()),
}
PAIRS = [("ARLOGIT", "GARCH_t"), ("NH_L_ens", "ARLOGIT"), ("H1_ens", "ARLOGIT"),
         ("GARCH_rc", "GARCH_t"), ("CMB_NH_L", "GARCH_rc"), ("CMB_LGBM", "GARCH_rc")]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def brier(p, y):
    return (p - y) ** 2


def logs(p, y):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def load(run: Path, tag: str):
    raw = run / "raw"
    meta = json.loads((run / "meta.json").read_text())
    te = meta["train_end"]
    y = np.load(raw / f"{tag}_y.npy").astype(float)
    P = {b: np.load(raw / f"{tag}_{b}.npy") for b in ("GARCH_t", "LGBM", "ARLOGIT", "GARCH_rc")}
    for arm in ("NH_L", "H1"):
        fs = sorted(glob.glob(str(raw / f"{tag}_rolling_{arm}_s*.npz")))
        P[arm + "_ens"] = np.mean([np.load(f)["p"] for f in fs], axis=0)
    P["CMB_NH_L"] = 0.5 * (P["GARCH_t"] + P["NH_L_ens"])
    P["CMB_LGBM"] = 0.5 * (P["GARCH_t"] + P["LGBM"])
    ok = np.zeros(len(y), bool)
    ok[te:] = True
    ok &= np.isfinite(y)
    for p in P.values():
        ok &= np.isfinite(p)
    dates = np.load(raw / "dates.npy", allow_pickle=True).astype(str)
    return y[ok], {k: np.clip(v[ok], EPS, 1 - EPS) for k, v in P.items()}, dates[ok]


def calib_slope(p, y):
    from scipy.optimize import minimize
    from scipy.special import logit

    x = logit(p)

    def nll(w):
        z = w[0] + w[1] * x
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    return float(minimize(nll, np.array([0.0, 1.0]), method="L-BFGS-B").x[1])


def main() -> None:
    out, md = {}, ["# E18 (post hoc): autoregressive logit and recalibrated GARCH_t", "",
                   "Brier diff = mean daily Brier(A) - Brier(B) x1000, negative favours A. Holm over the six pairs.", ""]
    for design, runs in DESIGNS.items():
        out[design] = {}
        for tag in ("tau0.05", "tau0.10"):
            per, pooled_d = [], {pr: [] for pr in PAIRS}
            for name in runs:
                y, P, dates = load(RES / name, tag)
                rows = []
                for a, b in PAIRS:
                    rb = dm_test(brier(P[a], y) - brier(P[b], y))
                    rl = dm_test(logs(P[a], y) - logs(P[b], y))
                    rows.append({"A": a, "B": b, "brier": rb, "log": rl})
                    pooled_d[(a, b)].append(dict(zip(dates, brier(P[a], y) - brier(P[b], y))))
                for key in ("brier", "log"):
                    for row, q in zip(rows, holm([x[key]["p_two_sided"] for x in rows])):
                        row[key]["p_holm"] = float(q)
                scores = {k: float(brier(P[k], y).mean()) for k in ("GARCH_t", "GARCH_rc", "ARLOGIT", "NH_L_ens", "H1_ens")}
                slopes = {k: calib_slope(P[k], y) for k in ("GARCH_t", "GARCH_rc", "ARLOGIT")}
                per.append({"series": name, "n": int(len(y)), "brier": scores, "slope": slopes, "dm": rows})
            pooled = []
            for (a, b), maps in pooled_d.items():
                common = sorted(set.intersection(*(set(m) for m in maps)))
                d = np.mean([[m[t] for t in common] for m in maps], axis=0)
                wins = sum(np.mean([m[t] for t in common]) < 0 for m in maps)
                res = dm_test(d)
                pooled.append({"A": a, "B": b, "n_days": len(common), "mean_diff": res["mean_diff"],
                               "p": res["p_two_sided"], "series_favour_A": int(wins)})
            for row, q in zip(pooled, holm([x["p"] for x in pooled])):
                row["p_holm"] = float(q)
            out[design][tag] = {"series": per, "pooled": pooled}
            md += [f"## {design} {tag}", "", "| A vs B | pooled diff | p | Holm | A lower | series with Holm<0.05 (Brier) |",
                   "|---|---:|---:|---:|---:|---|"]
            for row in pooled:
                sig = [s["series"] for s in per for x in s["dm"]
                       if x["A"] == row["A"] and x["B"] == row["B"] and x["brier"]["p_holm"] < 0.05]
                md.append(f"| {row['A']} vs {row['B']} | {1000*row['mean_diff']:+.2f} | {row['p']:.3f} | {row['p_holm']:.3f} | "
                          f"{row['series_favour_A']} of {len(per)} | {', '.join(sig) or 'none'} |")
            md.append("")
            md.append("| series | Brier GARCH_t | GARCH_rc | ARLOGIT | NH_L | H1 | slope GARCH_t | GARCH_rc | ARLOGIT |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for s in per:
                b, sl = s["brier"], s["slope"]
                md.append(f"| {s['series']} | {b['GARCH_t']:.4f} | {b['GARCH_rc']:.4f} | {b['ARLOGIT']:.4f} | {b['NH_L_ens']:.4f} | "
                          f"{b['H1_ens']:.4f} | {sl['GARCH_t']:.2f} | {sl['GARCH_rc']:.2f} | {sl['ARLOGIT']:.2f} |")
            md.append("")
    (RES / "e18.json").write_text(json.dumps(out, indent=1, default=float))
    (RES / "E18.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
