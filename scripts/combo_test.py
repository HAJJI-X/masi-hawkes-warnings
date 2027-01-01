#!/usr/bin/env python3
"""E17: equal weight combination of GARCH_t with each neural ensemble, scored against GARCH_t.

combo = 0.5 * GARCH_t + 0.5 * ensemble. The weight is fixed and never tuned.
Per series: HAC Diebold Mariano on Brier differences, Holm over the four combinations and both cuts.
Pooled: the same test on the series average over shared dates, Holm over the same set.

Usage: combo_test.py --window main|w2|e14|e13 -> results/COMBO_<WINDOW>.md and combo_<window>.json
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
from pooled_test import DIRS, EPS, RES, forecast, holm  # noqa: E402

ARMS = ["N_ens", "NH_L_ens", "T_ens", "TH_L_ens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=list(DIRS))
    args = ap.parse_args()
    out = {"per_series": [], "pooled": []}
    pooled_in = {}
    for tag in ("tau0.05", "tau0.10"):
        per = {}
        for s, d in DIRS[args.window].items():
            run = RES / d
            if not (run / "meta.json").exists():
                continue
            te = json.loads((run / "meta.json").read_text())["train_end"]
            raw = run / "raw"
            y = np.load(raw / f"{tag}_y.npy")[te:]
            dates = np.load(raw / "dates.npy")[te:]
            g = np.clip(forecast(raw, tag, "GARCH_t")[te:], EPS, 1 - EPS)
            lg = (g - y) ** 2
            per[s] = {"dates": dates}
            for a in ARMS:
                p = forecast(raw, tag, a)
                if p is None:
                    continue
                c = 0.5 * g + 0.5 * np.clip(p[te:], EPS, 1 - EPS)
                d = (c - y) ** 2 - lg
                per[s][a] = d
                t = dm_test(d)
                out["per_series"].append({"series": s, "tau": tag, "arm": a, "mean_diff": t["mean_diff"],
                                          "p": t["p_two_sided"], "brier_combo": float(((c - y) ** 2).mean()),
                                          "brier_garch": float(lg.mean())})
        pooled_in[tag] = per
    ps = out["per_series"]
    for s in {r["series"] for r in ps}:
        rows = [r for r in ps if r["series"] == s]
        for r, q in zip(rows, holm(np.array([r["p"] for r in rows]))):
            r["p_holm"] = float(q)
    for tag, per in pooled_in.items():
        if len(per) < 2:
            continue
        shared = sorted(set.intersection(*[set(v["dates"].tolist()) for v in per.values()]))
        for a in ARMS:
            diffs = []
            for v in per.values():
                if a not in v:
                    break
                idx = {x: i for i, x in enumerate(v["dates"].tolist())}
                diffs.append(np.array([v[a][idx[x]] for x in shared]))
            else:
                t = dm_test(np.mean(diffs, axis=0))
                out["pooled"].append({"tau": tag, "arm": a, "n_series": len(diffs), "n_days": len(shared),
                                      "mean_diff": t["mean_diff"], "p": t["p_two_sided"],
                                      "series_favour_combo": int(sum(x.mean() < 0 for x in diffs))})
    for r, q in zip(out["pooled"], holm(np.array([r["p"] for r in out["pooled"]]))):
        r["p_holm"] = float(q)
    md = [f"# E17 combination 0.5 GARCH_t + 0.5 network vs GARCH_t ({args.window})", "",
          "Negative diff favours the combination. Brier x1000.", "", "## Pooled", "",
          "| cut | arm | diff | p | Holm | combo lower on |", "|---|---|---:|---:|---:|---:|"]
    md += [f"| {r['tau']} | {r['arm']} | {1000 * r['mean_diff']:+.3f} | {r['p']:.3f} | {r['p_holm']:.3f} | "
           f"{r['series_favour_combo']} of {r['n_series']} |" for r in out["pooled"]]
    md += ["", "## Per series", "", "| series | cut | arm | diff | p | Holm |", "|---|---|---|---:|---:|---:|"]
    md += [f"| {r['series']} | {r['tau']} | {r['arm']} | {1000 * r['mean_diff']:+.3f} | {r['p']:.3f} | {r['p_holm']:.3f} |"
           for r in sorted(ps, key=lambda r: (r["series"], r["tau"], r["arm"]))]
    (RES / f"combo_{args.window}.json").write_text(json.dumps(out, indent=1))
    (RES / f"COMBO_{args.window.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:16]))


if __name__ == "__main__":
    main()
