#!/usr/bin/env python3
"""Day-ahead hybrid neural vs neural-only vs GARCH on returns-native MASI."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.returns import load_log_returns, mirrored_thresholds, two_tail_labels  # noqa: E402
from models.hybrid_neural import HybridConfig, fit_predict_hybrid  # noqa: E402


def _garch_probs(
    r: np.ndarray, u_L: float, train_end: int, test_start: int, return_p: bool = False
) -> dict:
    """Same-target P(r_t < -u_L) from GARCH-t, refit every 63 days."""
    import pandas as pd

    from models.garch_fit import fit_garch

    n = len(r)
    thr = -u_L
    p = np.full(n, np.nan)
    origin = test_start
    series = pd.Series(r)
    while origin < n:
        end = min(origin + 63, n)
        try:
            res = fit_garch(series.iloc[:origin], vol="GARCH", dist="t")
            params = res.params
            omega = float(params["omega"])
            alpha = float(params["alpha[1]"])
            beta = float(params["beta[1]"])
            mu_pct = float(params["mu"])
            nu = float(params["nu"])
            dist = res.model.distribution
            y_pct = r * 100.0
            thr_pct = float(thr) * 100.0
            sigma2 = float(res.conditional_volatility.iloc[-1]) ** 2
            e_last = float(y_pct[origin - 1] - mu_pct)
            sigma2 = omega + alpha * e_last**2 + beta * sigma2
            for t in range(origin, end):
                sigma_t = float(np.sqrt(max(sigma2, 1e-12)))
                z = (thr_pct - mu_pct) / sigma_t
                p[t] = float(np.asarray(dist.cdf(np.asarray([z]), np.asarray([nu]))).ravel()[0])
                e_t = float(y_pct[t] - mu_pct)
                sigma2 = omega + alpha * e_t**2 + beta * sigma2
        except Exception:
            rate = float(np.mean(r[:origin] <= thr))
            p[origin:end] = rate
        origin = end
    mask = np.arange(n) >= test_start
    y = (r <= thr).astype(float)
    pp = np.clip(p[mask], 1e-6, 1 - 1e-6)
    yy = y[mask]
    ok = np.isfinite(pp)
    pp = pp[ok]
    yy = yy[ok]
    return {
        "brier": float(np.mean((pp - yy) ** 2)),
        "log_score": float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))),
        "mean_p": float(pp.mean()),
        "n_test": int(len(pp)),
        "event_rate_test": float(yy.mean()),
        **({"p_full": p} if return_p else {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--returns",
        type=Path,
        default=ROOT / "data/raw/longer_masi/zenodo_21879963/masi_log_returns_candidate.csv",
    )
    ap.add_argument("--tail-share", type=float, default=0.05)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=20)
    ap.add_argument("--backbone", choices=["mlp", "gru", "scalar"], default="gru")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--run-id", default="")
    ap.add_argument(
        "--full-ablation",
        action="store_true",
        help="Also fit scalar kernel-only (H1) with loss kernel.",
    )
    args = ap.parse_args()

    df = load_log_returns(args.returns)
    r = df["log_ret"].to_numpy(dtype=float)
    n = len(r)
    train_end = int(n * args.train_frac)
    # freeze threshold on train only
    u_L, u_R = mirrored_thresholds(r[:train_end], tail_share=args.tail_share)
    y_L, y_R = two_tail_labels(r, u_L, u_R)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("hybrid_%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / "hybrid_neural_hawkes" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    common = dict(
        r=r,
        y_L=y_L,
        y_R=y_R,
        train_end=train_end,
        test_start=train_end,
    )

    rows = {}
    jobs = [
        ("N_neural_only", args.backbone, False, True),
        ("NH_L_hybrid", args.backbone, True, True),
        ("NH_LR_hybrid", args.backbone, True, False),
    ]
    if args.full_ablation:
        jobs.append(("H1_kernel_only", "scalar", True, True))

    for name, backbone, use_k, loss_only in jobs:
        print(f"[hybrid] fitting {name}…", flush=True)
        cfg = HybridConfig(
            backbone=backbone,
            hidden=args.hidden,
            seq_len=args.seq_len,
            use_kernel=use_k,
            loss_only_kernel=loss_only,
            epochs=args.epochs,
            device=args.device,
        )
        fit = fit_predict_hybrid(**common, cfg=cfg)
        rows[name] = {k: v for k, v in fit.items() if k not in ("p", "y", "test_idx")}
        np.savez(
            out_dir / f"{name}_forecasts.npz",
            p=fit["p"],
            y=fit["y"],
            test_idx=fit["test_idx"],
        )
        print(
            f"[hybrid] {name}: Brier={fit['brier']:.4f} log={fit['log_score']:.4f} "
            f"A_L={fit['A_L']:.4f} H={fit['half_life']}",
            flush=True,
        )

    print("[hybrid] GARCH-t same-target…", flush=True)
    rows["GARCH_t"] = _garch_probs(r, u_L, train_end, train_end)

    summary = {
        "run_id": run_id,
        "returns": str(args.returns),
        "n": n,
        "train_end": train_end,
        "tail_share": args.tail_share,
        "u_L": u_L,
        "u_R": u_R,
        "backbone": args.backbone,
        "epochs": args.epochs,
        "models": rows,
        "rights": "zenodo_21879963_CC_BY_SA_derived_returns",
        "gap": "neural background ± explicit event kernel vs GARCH same-target",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "# Hybrid neural + event kernel",
        "",
        f"Sample n={n}, train_end={train_end}, tau={args.tail_share}, backbone={args.backbone}",
        "",
        "| Model | Brier | Log | mean p | A_L | half-life |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in rows.items():
        lines.append(
            f"| {k} | {v.get('brier', float('nan')):.4f} | {v.get('log_score', float('nan')):.4f} | "
            f"{v.get('mean_p', float('nan')):.4f} | {v.get('A_L', '')} | {v.get('half_life', '')} |"
        )
    lines += [
        "",
        "Read: NH vs N isolates the kernel. Both vs GARCH is the AI timing claim.",
        "Pilot protocol lean version; full grid is in docs/experiments/HYBRID_NEURAL.md.",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"[hybrid] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
