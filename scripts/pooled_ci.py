#!/usr/bin/env python3
"""95% intervals for the pooled Brier differences against GARCH_t (post hoc).

The pooled test reports a mean difference and a two sided normal p value, so the HAC standard
error is |mean| / z with z the normal quantile of 1 - p/2. Writes results/POOLED_CI.md.
"""

import json
from pathlib import Path

from scipy.stats import norm

RES = Path(__file__).resolve().parents[1] / "results"
out = {}
md = ["# Pooled Brier differences against GARCH_t with 95% intervals (x1000)", ""]
for win in ("main", "w2", "e14", "e13"):
    d = json.loads((RES / f"pooled_{win}.json").read_text())
    md += [f"## {win}", "", "| cut | A | mean | 95% CI | p |", "|---|---|---:|---|---:|"]
    for tag, rows in d.items():
        for r in rows:
            if r["B"] != "GARCH_t":
                continue
            z = norm.ppf(1 - r["p"] / 2)
            se = abs(r["mean_diff"]) / z if z > 0 else float("nan")
            lo, hi = r["mean_diff"] - 1.96 * se, r["mean_diff"] + 1.96 * se
            out.setdefault(win, {}).setdefault(tag, {})[r["A"]] = {"mean": r["mean_diff"], "ci95": [lo, hi], "p": r["p"]}
            md.append(f"| {tag} | {r['A']} | {1000*r['mean_diff']:+.2f} | {1000*lo:+.2f} to {1000*hi:+.2f} | {r['p']:.3f} |")
    md.append("")
import json as _j
(RES / "pooled_ci.json").write_text(_j.dumps(out, indent=1))
(RES / "POOLED_CI.md").write_text("\n".join(md))
print("\n".join(md))
