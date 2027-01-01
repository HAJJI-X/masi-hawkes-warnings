"""GARCH-family baselines (usual volatility models)."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult

VolSpec = Literal["GARCH", "EGARCH", "GJR"]


def fit_garch(
    returns: pd.Series,
    dist: str = "t",
    p: int = 1,
    q: int = 1,
    vol: VolSpec = "GARCH",
) -> ARCHModelResult:
    """
    Fit a constant-mean volatility model.

    arch expects percent returns, so we scale by 100.
    Default Student-t errors match common MASI / emerging-market practice.
    vol: GARCH (symmetric), EGARCH or GJR (asymmetric / leverage).
    """
    # arch implements GJR-GARCH as GARCH with asymmetric order o>0
    arch_vol = "EGARCH" if vol == "EGARCH" else "GARCH"
    o = 1 if vol in {"EGARCH", "GJR"} else 0
    am = arch_model(
        returns * 100.0,
        mean="Constant",
        vol=arch_vol,
        p=p,
        o=o,
        q=q,
        dist=dist,
    )
    return am.fit(disp="off")


def conditional_vol(res: ARCHModelResult) -> pd.Series:
    """Conditional volatility back on the log-return scale."""
    return res.conditional_volatility / 100.0


def persistence(res: ARCHModelResult, vol: VolSpec = "GARCH") -> float | None:
    """Simple persistence summary when parameters exist."""
    p = res.params
    try:
        if vol == "GARCH":
            return float(p.get("alpha[1]", 0.0) + p.get("beta[1]", 0.0))
        if vol == "GJR":
            # rough GJR persistence: alpha + beta + 0.5*gamma
            return float(
                p.get("alpha[1]", 0.0)
                + p.get("beta[1]", 0.0)
                + 0.5 * p.get("gamma[1]", 0.0)
            )
        if vol == "EGARCH":
            return float(abs(p.get("beta[1]", float("nan"))))
    except Exception:
        return None
    return None


def fit_garch_family(
    returns: pd.Series,
    specs: tuple[VolSpec, ...] = ("GARCH", "EGARCH", "GJR"),
    dist: str = "t",
) -> dict[str, dict[str, Any]]:
    """Fit several specs and return compact metrics."""
    out: dict[str, dict[str, Any]] = {}
    for vol in specs:
        res = fit_garch(returns, dist=dist, vol=vol)
        out[vol] = {
            "aic": float(res.aic),
            "bic": float(res.bic),
            "loglik": float(res.loglikelihood),
            "persistence": persistence(res, vol=vol),
            "success": True,
        }
    return out
