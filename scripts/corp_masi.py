#!/usr/bin/env python3
"""Exact CORP Brier decomposition (Dimitriadis, Gneiting and Jordan 2021) for every model on one run.

Replaces the binned Murphy split for prose claims: the binned split leaves residuals as large as the gaps between
models. Usage: corp_masi.py [run_dir] -> <run_dir>/corp.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from corp_decomp import corp  # noqa: E402
from pooled_test import EPS, forecast  # noqa: E402

MODELS = ["RATE", "LOGIT", "LGBM", "GARCH_t", "GJR_t", "N_ens", "NH_L_ens", "NH_LR_ens", "T_ens", "TH_L_ens", "H1_ens"]
run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/e1_e3_masi"
te = json.loads((run / "meta.json").read_text())["train_end"]
out = {}
for tag in ("tau0.05", "tau0.10"):
    y = np.load(run / "raw" / f"{tag}_y.npy")[te:]
    out[tag] = {}
    for m in MODELS:
        p = forecast(run / "raw", tag, m)
        if p is not None:
            out[tag][m] = corp(np.clip(p[te:], EPS, 1 - EPS), y)
    for m, d in out[tag].items():
        print(tag, f"{m:10s}", {k: round(1000 * v, 2) for k, v in d.items()})
(run / "corp.json").write_text(json.dumps(out, indent=1))
