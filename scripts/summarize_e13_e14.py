#!/usr/bin/env python3
"""Summary tables for E13 (14 international indices) and E14 (volatility relative extreme loss days, Moroccan series).

For each series and cut: test days, event rate, best Brier model, and the Holm adjusted Brier DM results for
the questions of the paper (kernel adds to network, network adds to kernel, anything beats GARCH_t), plus
the pooled tests. Writes results/SUMMARY_E13_E14.md and .json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EM = ["BVSP", "MERV", "MXX", "KS11", "TWII", "HSI", "SZSE"]
DEV = ["GSPC", "FTSE", "GDAXI", "FCHI", "IBEX", "N225", "AORD"]
MOR = ["MASI", "ATW", "BCP", "BOA", "CIH", "ATL"]
Q = [("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("N_ens", "H1_ens"), ("H1_ens", "GARCH_t"),
     ("NH_L_ens", "GARCH_t"), ("TH_L_ens", "GARCH_t")]


def cell(dm, a, b):
    for d in dm:
        if d["A"] == a and d["B"] == b:
            x = d["brier"]
            s = "+" if x["mean_diff"] < 0 else "-"
            star = "*" if x["p_holm"] < 0.05 else ""
            return f"{s}{star}"
    return "."


def main() -> None:
    md = ["# E13 and E14 summary", "",
          "Cell: + means A has the lower Brier, - means higher; * means Holm adjusted DM p < 0.05.", ""]
    js = {}
    for grp, names, pre in (("E14 Moroccan, volatility relative extreme loss days", MOR, "e14"),
                            ("E13 emerging", EM, "e13"), ("E13 developed", DEV, "e13")):
        for tau in ("tau0.10_rolling", "tau0.05_rolling"):
            md += [f"## {grp}, {tau[:8]}", "",
                   "| Series | days | rate | best Brier | " + " | ".join(f"{a[:-4] if a.endswith('_ens') else a} vs {b[:-4] if b.endswith('_ens') else b}" for a, b in Q) + " | MCS |",
                   "|---|---:|---:|---|" + "---|" * (len(Q) + 1)]
            for s in names:
                f = RES / f"{pre}_{s}" / "analysis.json"
                if not f.exists():
                    md.append(f"| {s} | missing |")
                    continue
                r = json.loads(f.read_text())["results"][tau]
                best = min(r["models"], key=lambda m: r["models"][m]["brier"])
                mcs = r.get("mcs_brier", {})
                inc = mcs.get("included", [])
                keep = f"{len(inc)} of {len(r['models'])}"
                md.append(f"| {s} | {r['n_test']} | {r['event_rate']:.3f} | {best.replace('_ens','')} {r['models'][best]['brier']:.4f} | "
                          + " | ".join(cell(r["dm"], a, b) for a, b in Q) + f" | {keep} |")
                js[f"{pre}_{s}_{tau}"] = {"best": best, "cells": {f"{a}|{b}": cell(r["dm"], a, b) for a, b in Q}}
            md.append("")
    for w in ("e14", "e13em", "e13dev", "e13"):
        f = RES / f"pooled_{w}.json"
        if not f.exists():
            continue
        p = json.loads(f.read_text())
        md += [f"## Pooled {w}", ""]
        for tag, rows in p.items():
            md.append(f"{tag}:")
            for x in rows:
                md.append(f"- {x['A']} vs {x['B']}: diff x1000 {x['mean_diff'] * 1000:+.3f}, p {x['p']:.3f}, Holm {x['p_holm']:.3f}, "
                          f"A lower on {x['series_favour_A']} of {x['n_series']} ({x['n_days']} shared days)")
            md.append("")
    (RES / "SUMMARY_E13_E14.md").write_text("\n".join(md))
    (RES / "SUMMARY_E13_E14.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
