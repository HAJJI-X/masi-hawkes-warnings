#!/usr/bin/env python3
"""Post hoc check: does the kernel only arm H1 stop too early?

H1 runs a fixed 1,500 epochs with no patience. In the single fit on the MASI its best epoch is 1,499,
so the loss may still be falling. This refits H1 on the MASI main window with rolling refits and three
seeds, exactly as run_hybrid_robust.py does, but with 6,000 epochs, and compares the Brier score of the
seed ensemble with the saved 1,500 epoch run.

Writes results/e1_e3_masi/h1_epoch_check.json. Nothing else changes.
Usage: python scripts/h1_epoch_check.py [--epochs 6000] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.returns import load_log_returns, mirrored_thresholds, two_tail_labels  # noqa: E402
from models.hybrid_neural import HybridConfig, fit_predict_hybrid  # noqa: E402

RUN = ROOT / "results/e1_e3_masi"
STEP = 63


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    meta = json.loads((RUN / "meta.json").read_text())
    src = ROOT / meta["returns"].split("cse-hawkes/", 1)[1]
    r = load_log_returns(src)["log_ret"].to_numpy(dtype=float)
    n, train_end = len(r), meta["train_end"]
    assert n == meta["n"]

    out = {"epochs": args.epochs}
    for tag in ("tau0.05", "tau0.10"):
        tau = float(tag[3:])
        u_L, u_R = mirrored_thresholds(r[:train_end], tail_share=tau)
        y_L, y_R = two_tail_labels(r, u_L, u_R)
        assert np.array_equal(y_L, np.load(RUN / "raw" / f"{tag}_y.npy")), "labels differ from the saved run"

        origins = list(range(train_end, n, STEP))
        if len(origins) > 1 and n - origins[-1] < 20:
            origins.pop()
        new, best_epochs = [], []
        for seed in range(3):
            p = np.full(n, np.nan)
            for k, o in enumerate(origins):
                cfg = HybridConfig(backbone="scalar", use_kernel=True, loss_only_kernel=True,
                                   epochs=args.epochs, patience=None, device=args.device, seed=seed)
                fit = fit_predict_hybrid(r, y_L, y_R, train_end=o, test_start=o, cfg=cfg)
                stop = n if k == len(origins) - 1 else origins[k + 1]
                keep = (fit["test_idx"] >= o) & (fit["test_idx"] < stop)
                p[fit["test_idx"][keep]] = fit["p"][keep]
                best_epochs.append(fit["best_epoch"])
            new.append(p)
        old = [np.load(RUN / "raw" / f"{tag}_rolling_H1_s{s}.npz")["p"] for s in range(3)]
        te = slice(train_end, n)
        y = y_L[te]
        p_new, p_old = np.mean(new, axis=0)[te], np.mean(old, axis=0)[te]
        out[tag] = {
            "brier_1500": float(np.mean((p_old - y) ** 2)),
            f"brier_{args.epochs}": float(np.mean((p_new - y) ** 2)),
            "max_abs_prob_gap": float(np.max(np.abs(p_new - p_old))),
            "best_epoch_median": float(np.median(best_epochs)),
            "share_best_in_last_5pct": float(np.mean(np.asarray(best_epochs) >= 0.95 * args.epochs)),
        }
        print(tag, out[tag], flush=True)
    (RUN / "h1_epoch_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
