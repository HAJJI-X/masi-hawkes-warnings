#!/usr/bin/env python3
"""Rough sensitivity of the MASI main window tests to the 89 missing sessions (post hoc).

No refit. On the full MASI calendar (masi_log_returns_full.csv), with the same test start date (10 Jun 2022):
- labels come from the cut of the full training block, so the missing extreme loss day is added and
  days near the old cut can flip;
- a missing session gets the saved forecast of the next session in the old series, which was issued with
  the same information (returns up to the last session before the gap);
- forecasts after a missing session are not updated for its return, so this is an approximation only.
Holm runs over the same 22 pairs as analyze_hybrid_robust.py, per cut and score.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dm_tests_2t import dm_test  # noqa: E402
from pooled_test import holm  # noqa: E402

DEP = ROOT / "data/raw/longer_masi/zenodo_21879963"
RUN = ROOT / "results/e1_e3_masi"
ARMS = ["N", "NH_L", "NH_LR", "T", "TH_L", "H1"]
PAIRS = [(a + "_ens", "GARCH_t") for a in ARMS] + [(a + "_ens", "LGBM") for a in ARMS]
PAIRS += [("NH_L_ens", "N_ens"), ("NH_LR_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("N_ens", "H1_ens"),
          ("NH_L_ens", "H1_ens"), ("T_ens", "H1_ens"), ("GJR_t", "GARCH_t"), ("LGBM", "GARCH_t"),
          ("GARCH_t", "RATE"), ("LOGIT", "RATE")]


def forecast(tag, m, te):
    raw = RUN / "raw"
    if m.endswith("_ens"):
        fs = sorted(glob.glob(str(raw / f"{tag}_rolling_{m[:-4]}_s*.npz")))
        return np.mean([np.load(f)["p"] for f in fs], axis=0)[te:]
    return np.load(raw / f"{tag}_{m}.npy")[te:]


def main() -> None:
    full = pd.read_csv(DEP / "masi_log_returns_full.csv", parse_dates=["date"]).set_index("date")["masi_logret"]
    te = json.loads((RUN / "meta.json").read_text())["train_end"]
    dates = pd.to_datetime(np.load(RUN / "raw/dates.npy"))[te:]
    known = set(dates)
    all_d = sorted(known | {d for d in full.index if d >= dates[0] and d not in known})
    pos = {d: i for i, d in enumerate(dates)}
    idx = [pos[d] if d in pos else int(np.searchsorted(dates.values, np.datetime64(d))) for d in all_d]
    n_train = int((full.index < dates[0]).sum())
    for tag, tau in (("tau0.05", 0.05), ("tau0.10", 0.10)):
        y = np.load(RUN / f"raw/{tag}_y.npy")[te:].astype(float)
        cut = -np.quantile(full.values[:n_train], tau)
        y_new = np.array([float(full[d] < -cut) for d in all_d])
        models = {m for p in PAIRS for m in p}
        p_old = {m: np.clip(forecast(tag, m, te), 1e-6, 1 - 1e-6) for m in models}
        p_new = {m: p_old[m][idx] for m in models}
        print(f"{tag}: events {int(y.sum())}/{len(y)} -> {int(y_new.sum())}/{len(y_new)}")
        for score in ("brier", "log"):
            def loss(p, yy):
                return (p - yy) ** 2 if score == "brier" else -(yy * np.log(p) + (1 - yy) * np.log(1 - p))
            h_old = holm(np.array([dm_test(loss(p_old[a], y) - loss(p_old[b], y))["p_two_sided"] for a, b in PAIRS]))
            h_new = holm(np.array([dm_test(loss(p_new[a], y_new) - loss(p_new[b], y_new))["p_two_sided"]
                                   for a, b in PAIRS]))
            for (a, b), o, q in zip(PAIRS, h_old, h_new):
                if min(o, q) < 0.2:
                    print(f"  {score} {a} vs {b}: Holm {o:.3f} -> {q:.3f}")


if __name__ == "__main__":
    main()
