#!/usr/bin/env python3
"""E16: week ahead use of the daily warnings. No new training.

For each model, take the 20% of test days with the highest warning probability. Report the share of those
days followed by at least one extreme loss day in a five session window starting on the warned day (t to t+4),
next to the same share over all test days (the base rate). The last four test days have no full window
and are dropped. A sign test over series compares each model with GARCH_t.

Usage: e16_week_ahead.py --window main|w2|e14|e13 -> results/E16_WEEK_<WINDOW>.md and e16_week_<window>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pooled_test import DIRS, RES, forecast  # noqa: E402

MODELS = ["GARCH_t", "GJR_t", "LOGIT", "LGBM", "H1_ens", "N_ens", "NH_L_ens", "T_ens", "TH_L_ens"]
H, SHARE = 5, 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=list(DIRS))
    args = ap.parse_args()
    rows = []
    for s, dname in DIRS[args.window].items():
        run = RES / dname
        if not (run / "meta.json").exists():
            continue
        te = json.loads((run / "meta.json").read_text())["train_end"]
        raw = run / "raw"
        for tag in ("tau0.05", "tau0.10"):
            y = np.load(raw / f"{tag}_y.npy")[te:]
            m = len(y) - (H - 1)
            wk = np.array([y[t:t + H].max() for t in range(m)])
            row = {"series": s, "tau": tag, "n": int(m), "base": float(wk.mean())}
            for name in MODELS:
                p = forecast(raw, tag, name)
                if p is None:
                    continue
                p = p[te:][:m]
                top = np.argsort(-p, kind="stable")[: int(SHARE * m)]
                row[name] = float(wk[top].mean())
            rows.append(row)

    md = [f"# E16 week ahead hit rate ({args.window})", "",
          f"Share of the top {int(100 * SHARE)}% warning days followed by an extreme loss day within {H} sessions (t to t+4).", ""]
    summary = []
    for tag in ("tau0.05", "tau0.10"):
        rr = [r for r in rows if r["tau"] == tag]
        md += [f"## {tag}", "", "| model | mean hit | mean base | above base | beats GARCH_t | sign test p |",
               "|---|---:|---:|---:|---:|---:|"]
        for name in MODELS:
            have = [r for r in rr if name in r]
            if not have:
                continue
            hit = np.mean([r[name] for r in have])
            base = np.mean([r["base"] for r in have])
            above = sum(r[name] > r["base"] for r in have)
            if name == "GARCH_t":
                wins, p, ties = "", "", 0
            else:
                diffs = [r[name] - r["GARCH_t"] for r in have]
                w, lose = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
                ties = len(diffs) - w - lose
                wins = w
                p = binomtest(w, w + lose, 0.5).pvalue if w + lose else 1.0
            summary.append({"tau": tag, "model": name, "mean_hit": float(hit), "mean_base": float(base),
                            "above_base": int(above), "beats_garch": wins, "ties": ties, "sign_p": p,
                            "n_series": len(have)})
            md.append(f"| {name} | {hit:.3f} | {base:.3f} | {above} of {len(have)} | "
                      f"{'' if name == 'GARCH_t' else f'{wins} of {len(have)}'} | "
                      f"{'' if name == 'GARCH_t' else f'{p:.3f}'} |")
        md.append("")
    md += ["## Per series", "", "| series | cut | base | " + " | ".join(MODELS) + " |",
           "|---|---|---:|" + "---:|" * len(MODELS)]
    md += [f"| {r['series']} | {r['tau']} | {r['base']:.3f} | " +
           " | ".join(f"{r[m]:.3f}" if m in r else "." for m in MODELS) + " |" for r in rows]
    (RES / f"e16_week_{args.window}.json").write_text(json.dumps({"per_series": rows, "summary": summary}, indent=1))
    (RES / f"E16_WEEK_{args.window.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[: 4 + 2 * (len(MODELS) + 4)]))


if __name__ == "__main__":
    main()
