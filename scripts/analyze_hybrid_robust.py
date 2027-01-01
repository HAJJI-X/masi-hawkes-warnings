#!/usr/bin/env python3
"""Scores for run_hybrid_robust.py: seed spread, seed ensembles, DM tests, calibration.

Writes analysis.json and ANALYSIS.md into the run directory.
d = loss(A) - loss(B) in every DM test, so a negative mean favours A.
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

ARMS = ["N", "NH_L", "NH_LR", "T", "TH_L", "H1"]
BENCH = ["GARCH_t", "GJR_t", "RATE", "LOGIT", "LGBM"]
EPS = 1e-6


def brier_v(p, y):
    return (p - y) ** 2


def log_v(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, y, bins=10):
    """Expected calibration error with equal count bins."""
    order = np.argsort(p)
    err, rows = 0.0, []
    for b in np.array_split(order, bins):
        gap = abs(p[b].mean() - y[b].mean())
        err += len(b) / len(p) * gap
        rows.append([float(p[b].mean()), float(y[b].mean()), int(len(b))])
    return float(err), rows


def murphy(p, y, bins=10):
    """Brier = reliability - resolution + uncertainty, with equal count bins.
    With binning the identity is approximate; the residual is reported."""
    order = np.argsort(p)
    base = y.mean()
    rel = res = 0.0
    for b in np.array_split(order, bins):
        w = len(b) / len(p)
        rel += w * (p[b].mean() - y[b].mean()) ** 2
        res += w * (y[b].mean() - base) ** 2
    unc = base * (1 - base)
    return {"reliability": float(rel), "resolution": float(res), "uncertainty": float(unc),
            "residual": float(np.mean((p - y) ** 2) - (rel - res + unc))}


def pr_auc(p, y):
    """Average precision: mean precision at the rank of each extreme loss day."""
    order = np.argsort(-p, kind="stable")
    hits = y[order]
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(np.sum(prec * hits) / max(hits.sum(), 1))


def mcs(losses: dict, size=0.10):
    import pandas as pd
    from arch.bootstrap import MCS

    m = MCS(pd.DataFrame(losses), size=size, reps=10000, block_size=10,
            bootstrap="stationary", method="R", seed=0)
    m.compute()
    pv = m.pvalues.iloc[:, 0].to_dict()
    return {"included": sorted(m.included), "pvalues": {k: float(v) for k, v in pv.items()}}


def top_share_hit(p, y, share=0.2):
    k = int(round(share * len(p)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean())


def holm(pvals):
    """Holm adjusted p values, same order as the input."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * pvals[j])
        adj[j] = min(1.0, run)
    return adj.tolist()


def summarize(p, y):
    e, rel = ece(p, y)
    return {
        "brier": float(brier_v(p, y).mean()),
        "log_score": float(log_v(p, y).mean()),
        "mean_p": float(p.mean()),
        "ece": e,
        "top20_hit": top_share_hit(p, y),
        "pr_auc": pr_auc(p, y),
        "murphy": murphy(p, y),
        "reliability": rel,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    raw = args.run_dir / "raw"
    meta = json.loads((args.run_dir / "meta.json").read_text())
    te = meta["train_end"]
    out = {"meta": meta, "results": {}}
    md = ["# Hybrid robustness analysis", ""]

    for tag in meta["taus"]:
        y_full = np.load(raw / f"{tag}_y.npy")
        for mode in ("fixed", "rolling"):
            files = {a: sorted(raw.glob(f"{tag}_{mode}_{a}_s*.npz")) for a in ARMS}
            if not any(files.values()):
                continue
            probs = {b: np.load(raw / f"{tag}_{b}.npy") for b in BENCH if (raw / f"{tag}_{b}.npy").exists()}
            seed_scores = {}
            for a, fs in files.items():
                if not fs:
                    continue
                P = np.stack([np.load(f)["p"] for f in fs])
                probs[a + "_ens"] = P.mean(0)
                seed_scores[a] = P
            # common test days where every forecast exists
            ok = np.arange(len(y_full)) >= te
            for v in probs.values():
                ok &= np.isfinite(v)
            y = y_full[ok]
            res = {"n_test": int(ok.sum()), "event_rate": float(y.mean()), "models": {}, "seeds": {}, "dm": []}
            for name, p in probs.items():
                res["models"][name] = summarize(np.clip(p[ok], EPS, 1 - EPS), y)
            for a, P in seed_scores.items():
                b = [float(brier_v(np.clip(s[ok], EPS, 1 - EPS), y).mean()) for s in P]
                lg = [float(log_v(s[ok], y).mean()) for s in P]
                res["seeds"][a] = {"n_seeds": len(b), "brier_mean": float(np.mean(b)), "brier_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                                   "brier_min": min(b), "brier_max": max(b), "log_mean": float(np.mean(lg))}
            pairs = [(a + "_ens", "GARCH_t") for a in seed_scores] + [(a + "_ens", "LGBM") for a in seed_scores]
            pairs += [("NH_L_ens", "N_ens"), ("NH_LR_ens", "N_ens"), ("TH_L_ens", "T_ens"),
                      ("N_ens", "H1_ens"), ("NH_L_ens", "H1_ens"), ("T_ens", "H1_ens"),
                      ("GJR_t", "GARCH_t"), ("LGBM", "GARCH_t"), ("GARCH_t", "RATE"), ("LOGIT", "RATE")]
            pairs = [(a, b) for a, b in pairs if a in probs and b in probs]
            for a, b in pairs:
                pa, pb = np.clip(probs[a][ok], EPS, 1 - EPS), np.clip(probs[b][ok], EPS, 1 - EPS)
                res["dm"].append({"A": a, "B": b,
                                  "brier": dm_test(brier_v(pa, y) - brier_v(pb, y)),
                                  "log": dm_test(log_v(pa, y) - log_v(pb, y))})
            mcs_models = [k for k in probs if not k.endswith("_s")]
            res["mcs_brier"] = mcs({k: brier_v(np.clip(probs[k][ok], EPS, 1 - EPS), y) for k in mcs_models})
            for key in ("brier", "log"):
                adj = holm(np.array([d[key]["p_two_sided"] for d in res["dm"]]))
                for d, q in zip(res["dm"], adj):
                    d[key]["p_holm"] = q
            # E10: learned kernel per refit (info rows: origin, best epoch, half life, A_L, A_R)
            res["kernel"] = {}
            for a in ("NH_L", "NH_LR", "TH_L", "H1"):
                if not files.get(a):
                    continue
                info = np.concatenate([np.load(f)["info"] for f in files[a]])
                res["kernel"][a] = {"half_life_median": float(np.median(info[:, 2])),
                                    "half_life_iqr": [float(np.percentile(info[:, 2], 25)), float(np.percentile(info[:, 2], 75))],
                                    "A_L_median": float(np.median(info[:, 3])),
                                    "A_R_median": float(np.median(info[:, 4])),
                                    "best_epoch_median": float(np.median(info[:, 1])),
                                    "n_fits": int(len(info))}
            out["results"][f"{tag}_{mode}"] = res

            md += [f"## {tag} {mode}  (n={res['n_test']}, event rate {res['event_rate']:.3f})", "",
                   "| Model | Brier | Log | mean p | ECE | REL | RES | top 20% hit | PR AUC | MCS p |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for name, s in res["models"].items():
                mp = res["mcs_brier"]["pvalues"].get(name, float("nan"))
                md.append(f"| {name} | {s['brier']:.4f} | {s['log_score']:.4f} | {s['mean_p']:.4f} | {s['ece']:.4f} | "
                          f"{s['murphy']['reliability']:.4f} | {s['murphy']['resolution']:.4f} | {s['top20_hit']:.3f} | "
                          f"{s['pr_auc']:.3f} | {mp:.3f} |")
            md += ["", "MCS 90% set (Brier): " + ", ".join(res["mcs_brier"]["included"])]
            md += ["", "| Seeds | n | Brier mean | sd | min | max |", "|---|---:|---:|---:|---:|---:|"]
            for a, s in res["seeds"].items():
                md.append(f"| {a} | {s['n_seeds']} | {s['brier_mean']:.4f} | {s['brier_sd']:.4f} | {s['brier_min']:.4f} | {s['brier_max']:.4f} |")
            md += ["", "| A vs B | Brier diff | p | p Holm | Log diff | p | p Holm |", "|---|---:|---:|---:|---:|---:|---:|"]
            for d in res["dm"]:
                bb, ll = d["brier"], d["log"]
                md.append(f"| {d['A']} vs {d['B']} | {bb['mean_diff']:+.5f} | {bb['p_two_sided']:.3f} | {bb['p_holm']:.3f} | "
                          f"{ll['mean_diff']:+.5f} | {ll['p_two_sided']:.3f} | {ll['p_holm']:.3f} |")
            md += ["", "| Kernel | half life median | IQR | A_L median | A_R median | best epoch median | fits |",
                   "|---|---:|---:|---:|---:|---:|---:|"]
            for a, k in res["kernel"].items():
                md.append(f"| {a} | {k['half_life_median']:.2f} | {k['half_life_iqr'][0]:.2f} to {k['half_life_iqr'][1]:.2f} | "
                          f"{k['A_L_median']:.3f} | {k['A_R_median']:.3f} | {k['best_epoch_median']:.0f} | {k['n_fits']} |")
            md.append("")

    (args.run_dir / "analysis.json").write_text(json.dumps(out, indent=2))
    (args.run_dir / "ANALYSIS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
