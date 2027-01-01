#!/usr/bin/env python3
"""Cross series summary for the paper (H1 to H3) and the E9 ablation table.

Reads analysis.json of every series run (rolling refits only) and writes
results/SUMMARY.md and summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dm_tests_2t import dm_test  # noqa: E402

RES = ROOT / "results"
SERIES = {"MASI": "e1_e3_masi", "ATW": "e8_ATW", "BCP": "e8_BCP", "BOA": "e8_BOA", "CIH": "e8_CIH", "ATL": "e8_ATL"}
MODELS = ["RATE", "LOGIT", "LGBM", "GARCH_t", "GJR_t", "N_ens", "NH_L_ens", "NH_LR_ens", "T_ens", "TH_L_ens", "H1_ens"]
KEY_PAIRS = [("NH_L_ens", "GARCH_t"), ("H1_ens", "GARCH_t"), ("N_ens", "GARCH_t"), ("T_ens", "GARCH_t"),
             ("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("N_ens", "H1_ens"), ("T_ens", "H1_ens"), ("NH_L_ens", "H1_ens")]
ALPHA = 0.05


def load(series_dir):
    f = RES / series_dir / "analysis.json"
    return json.loads(f.read_text())["results"] if f.exists() else None


def verdict(d):
    """'A' if A significantly better after Holm, 'B' if B, '=' otherwise."""
    if d["brier"]["p_holm"] < ALPHA:
        return "A" if d["brier"]["mean_diff"] < 0 else "B"
    return "="


def main() -> None:
    import argparse

    global SERIES
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="main", choices=["main", "w2"])
    window = ap.parse_args().window
    if window == "w2":
        SERIES = {s: f"w2_{s}" for s in SERIES}
    out = {"series": {}, "pairs": {}, "e9": {}}
    md = [f"# Cross series summary ({window} window)", "", f"Rolling refits. Verdicts use DM on Brier with Holm, alpha {ALPHA}.", ""]
    for tag in ("tau0.05", "tau0.10"):
        md += [f"## {tag}: Brier by series (best in each column marked *)", "",
               "| Model | " + " | ".join(SERIES) + " |", "|---|" + "---:|" * len(SERIES)]
        table = {}
        for name, d in SERIES.items():
            a = load(d)
            if a and f"{tag}_rolling" in a:
                table[name] = a[f"{tag}_rolling"]
        best = {s: min((v["models"][m]["brier"], m) for m in MODELS if m in v["models"])[1] for s, v in table.items()}
        for m in MODELS:
            cells = []
            for s in SERIES:
                if s in table and m in table[s]["models"]:
                    b = table[s]["models"][m]["brier"]
                    cells.append(f"{b:.4f}{'*' if best[s] == m else ''}")
                else:
                    cells.append("")
            md.append(f"| {m} | " + " | ".join(cells) + " |")
        md += ["", "| MCS 90% contains | " + " | ".join(SERIES) + " |", "|---|" + "---|" * len(SERIES)]
        for m in MODELS:
            md.append(f"| {m} | " + " | ".join(("yes" if m in table[s]["mcs_brier"]["included"] else "no") if s in table else ""
                                              for s in SERIES) + " |")
        md += ["", f"## {tag}: pair verdicts (A better, B better, = no significant difference)", "",
               "| A vs B | " + " | ".join(SERIES) + " | A wins | B wins |", "|---|" + "---|" * len(SERIES) + "---:|---:|"]
        for A, B in KEY_PAIRS:
            row, wa, wb = [], 0, 0
            for s in SERIES:
                d = next((x for x in table.get(s, {}).get("dm", []) if x["A"] == A and x["B"] == B), None)
                if d is None:
                    row.append("")
                    continue
                v = verdict(d)
                wa += v == "A"
                wb += v == "B"
                row.append(f"{v} ({d['brier']['mean_diff']:+.4f})")
                out["pairs"].setdefault(f"{tag}|{A}|{B}", {})[s] = {"verdict": v, "diff": d["brier"]["mean_diff"],
                                                                   "p_holm": d["brier"]["p_holm"]}
            md.append(f"| {A} vs {B} | " + " | ".join(row) + f" | {wa} | {wb} |")
        md += ["", f"## {tag}: warning quality, share of extreme loss days in the top 20% of warnings", "",
               "| Model | " + " | ".join(SERIES) + " |", "|---|" + "---:|" * len(SERIES)]
        for m in MODELS:
            md.append(f"| {m} | " + " | ".join(f"{table[s]['models'][m]['top20_hit']:.3f}" if s in table and m in table[s]["models"] else ""
                                              for s in SERIES) + " |")
        md += ["", "| Event rate | " + " | ".join(f"{table[s]['event_rate']:.3f}" if s in table else "" for s in SERIES) + " |", ""]
        out["series"][tag] = {s: {"n_test": v["n_test"], "event_rate": v["event_rate"],
                                  "brier": {m: v["models"][m]["brier"] for m in MODELS if m in v["models"]},
                                  "mcs": v["mcs_brier"]["included"]} for s, v in table.items()}

    # E9: each ablation against seeds 0 to 4 of the main NH_L run, MASI, rolling
    main_raw = RES / "e1_e3_masi/raw"
    if window == "w2":
        main_raw = RES / "__none__"
    md += ["## E9 ablations (NH_L, MASI, five seed ensembles, rolling)", "",
           "| Variant | tau | Brier | Log | Brier diff vs main | DM p |", "|---|---|---:|---:|---:|---:|"]
    for var in ("main", "seq10", "seq60", "hid16", "hid64", "hid128", "fixedH"):
        raw = main_raw if var == "main" else RES / f"e9_{var}/raw"
        if not raw.exists() or not main_raw.exists():
            continue
        for tag in ("tau0.05", "tau0.10"):
            fs = [raw / f"{tag}_rolling_NH_L_s{k}.npz" for k in range(5)]
            if not all(f.exists() for f in fs):
                continue
            y = np.load(main_raw / f"{tag}_y.npy")
            te = json.loads((RES / "e1_e3_masi/meta.json").read_text())["train_end"]
            p = np.mean([np.load(f)["p"] for f in fs], axis=0)[te:]
            p0 = np.mean([np.load(main_raw / f"{tag}_rolling_NH_L_s{k}.npz")["p"] for k in range(5)], axis=0)[te:]
            yy = y[te:]
            p, p0 = np.clip(p, 1e-6, 1 - 1e-6), np.clip(p0, 1e-6, 1 - 1e-6)
            b = float(np.mean((p - yy) ** 2))
            lg = float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
            d = dm_test((p - yy) ** 2 - (p0 - yy) ** 2)
            out["e9"][f"{var}|{tag}"] = {"brier": b, "log": lg, "diff": d["mean_diff"], "p": d["p_two_sided"]}
            md.append(f"| {var} | {tag} | {b:.4f} | {lg:.4f} | {d['mean_diff']:+.5f} | {d['p_two_sided']:.3f} |")

    suffix = "" if window == "main" else "_w2"
    (RES / f"summary{suffix}.json").write_text(json.dumps(out, indent=2))
    (RES / f"SUMMARY{suffix.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
