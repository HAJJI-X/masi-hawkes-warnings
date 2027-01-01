#!/usr/bin/env python3
"""E12: pooled test of H3 across the six series.

For each pair of models and each cut, the daily Brier loss differences of every series are
averaged on the dates all series share, then a Diebold Mariano test with HAC variance is run
on that average. A sign count of significant series wins is reported next to it.

Usage: pooled_test.py [--window main|w2|e14|e13|e13em|e13dev]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dm_tests_2t import dm_test  # noqa: E402

RES = ROOT / "results"
DIRS = {"main": {"MASI": "e1_e3_masi", "ATW": "e8_ATW", "BCP": "e8_BCP", "BOA": "e8_BOA", "CIH": "e8_CIH", "ATL": "e8_ATL"},
        "w2": {s: f"w2_{s}" for s in ("MASI", "ATW", "BCP", "BOA", "CIH", "ATL")},
        "e14": {s: f"e14_{s}" for s in ("MASI", "ATW", "BCP", "BOA", "CIH", "ATL")},
        "e13em": {s: f"e13_{s}" for s in ("BVSP", "MERV", "MXX", "KS11", "TWII", "HSI", "SZSE")},
        "e13dev": {s: f"e13_{s}" for s in ("GSPC", "FTSE", "GDAXI", "FCHI", "IBEX", "N225", "AORD")},
        "e13": {s: f"e13_{s}" for s in ("BVSP", "MERV", "MXX", "KS11", "TWII", "HSI", "SZSE",
                                        "GSPC", "FTSE", "GDAXI", "FCHI", "IBEX", "N225", "AORD")}}
PAIRS = [("NH_L_ens", "GARCH_t"), ("H1_ens", "GARCH_t"), ("N_ens", "GARCH_t"), ("T_ens", "GARCH_t"),
         ("TH_L_ens", "GARCH_t"), ("NH_L_ens", "LGBM"), ("H1_ens", "LGBM"),
         ("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("N_ens", "H1_ens"), ("NH_L_ens", "H1_ens")]
EPS = 1e-6


def forecast(raw, tag, name):
    if name.endswith("_ens"):
        fs = sorted(raw.glob(f"{tag}_rolling_{name[:-4]}_s*.npz"))
        return np.mean([np.load(f)["p"] for f in fs], axis=0) if fs else None
    f = raw / f"{tag}_{name}.npy"
    return np.load(f) if f.exists() else None


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj, run = np.empty(m), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * pvals[j])
        adj[j] = min(1.0, run)
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=list(DIRS))
    args = ap.parse_args()
    dirs = DIRS[args.window]
    out, md = {}, [f"# E12 pooled test across series ({args.window} window)", "",
                   "d = Brier(A) minus Brier(B), averaged over series on shared dates. Negative favours A.", ""]
    for tag in ("tau0.05", "tau0.10"):
        per = {}
        for s, d in dirs.items():
            run = RES / d
            if not (run / "meta.json").exists():
                continue
            te = json.loads((run / "meta.json").read_text())["train_end"]
            raw = run / "raw"
            dates = np.load(raw / "dates.npy")[te:]
            y = np.load(raw / f"{tag}_y.npy")[te:]
            per[s] = (dates, y, raw, te)
        if len(per) < 2:
            continue
        shared = sorted(set.intersection(*[set(v[0].tolist()) for v in per.values()]))
        rows = []
        for A, B in PAIRS:
            diffs = []
            for s, (dates, y, raw, te) in per.items():
                pa, pb = forecast(raw, tag, A), forecast(raw, tag, B)
                if pa is None or pb is None:
                    break
                pa, pb = np.clip(pa[te:], EPS, 1 - EPS), np.clip(pb[te:], EPS, 1 - EPS)
                d = (pa - y) ** 2 - (pb - y) ** 2
                idx = {x: i for i, x in enumerate(dates.tolist())}
                diffs.append(np.array([d[idx[x]] for x in shared]))
            else:
                avg = np.mean(diffs, axis=0)
                t = dm_test(avg)
                rows.append({"A": A, "B": B, "n_series": len(diffs), "n_days": len(shared),
                             "mean_diff": t["mean_diff"], "p": t["p_two_sided"],
                             "series_favour_A": int(sum(x.mean() < 0 for x in diffs))})
        for r, q in zip(rows, holm(np.array([r["p"] for r in rows]))):
            r["p_holm"] = float(q)
        out[tag] = rows
        md += [f"## {tag} ({len(per)} series, {len(shared)} shared days)", "",
               "| A vs B | mean diff x1000 | p | p Holm | series where A is lower |", "|---|---:|---:|---:|---:|"]
        for r in rows:
            md.append(f"| {r['A']} vs {r['B']} | {1000 * r['mean_diff']:+.3f} | {r['p']:.3f} | {r['p_holm']:.3f} | "
                      f"{r['series_favour_A']} of {r['n_series']} |")
        md.append("")
    (RES / f"pooled_{args.window}.json").write_text(json.dumps(out, indent=2))
    (RES / f"POOLED_{args.window.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
