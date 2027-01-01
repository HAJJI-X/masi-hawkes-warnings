#!/usr/bin/env python3
"""E17 check, post hoc: does a network partner beat the best non GARCH control partner inside the combination?

Pooled HAC DM of Brier(0.5 GARCH_t + 0.5 net) minus Brier(0.5 GARCH_t + 0.5 LGBM), and the same against
0.5 GARCH_t + 0.5 LOGIT. Holm over all pairs and both cuts. Writes COMBO_PARTNER_<WINDOW>.md and .json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from combo_checks import NETS, load  # noqa: E402
from dm_tests_2t import dm_test  # noqa: E402
from pooled_test import DIRS, RES, holm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=list(DIRS))
    args = ap.parse_args()
    rows = []
    for tag in ("tau0.05", "tau0.10"):
        per = load(args.window, tag)
        shared = sorted(set.intersection(*[set(v["dates"].tolist()) for v in per.values()]))
        for ctrl in ("LGBM", "LOGIT"):
            for a in NETS:
                diffs = []
                for v in per.values():
                    ca = 0.5 * v["GARCH_t"] + 0.5 * v[a]
                    cb = 0.5 * v["GARCH_t"] + 0.5 * v[ctrl]
                    d = (ca - v["y"]) ** 2 - (cb - v["y"]) ** 2
                    idx = {k: i for i, k in enumerate(v["dates"].tolist())}
                    diffs.append(d[[idx[k] for k in shared]])
                t = dm_test(np.mean(diffs, axis=0))
                rows.append({"tau": tag, "net": a, "control": ctrl, "mean_diff": t["mean_diff"], "p": t["p_two_sided"],
                             "net_better_on": int(sum(z.mean() < 0 for z in diffs)), "n_series": len(diffs)})
    for r, q in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = float(q)
    md = [f"# Combination partner test ({args.window}), post hoc", "",
          "d = Brier(GARCH_t + net) - Brier(GARCH_t + control), equal weights. Negative favours the network partner.", "",
          "| cut | net | control | diff x1000 | p | Holm | net better on |", "|---|---|---|---:|---:|---:|---:|"]
    md += [f"| {r['tau']} | {r['net']} | {r['control']} | {1000 * r['mean_diff']:+.3f} | {r['p']:.3f} | {r['p_holm']:.3f} | "
           f"{r['net_better_on']} of {r['n_series']} |" for r in rows]
    (RES / f"combo_partner_{args.window}.json").write_text(json.dumps(rows, indent=1))
    (RES / f"COMBO_PARTNER_{args.window.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
