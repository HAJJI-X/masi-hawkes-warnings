"""Load prices / returns and pick out the worst days."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load a CSV with columns date, close; ensure log_ret exists."""
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    if "log_ret" not in df.columns:
        df["log_ret"] = np.log(df["close"]).diff()
    return df.dropna(subset=["log_ret"]).reset_index(drop=True)


def load_log_returns(
    path: str | Path,
    date_col: str = "date",
    ret_col: str = "masi_logret",
) -> pd.DataFrame:
    """Load a returns-native CSV (no closes). Columns renamed to date, log_ret."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    dkey = date_col.lower()
    rkey = ret_col.lower()
    if dkey not in cols:
        raise ValueError(f"missing date column {date_col!r}; have {list(df.columns)}")
    if rkey not in cols:
        # allow log_ret alias
        if "log_ret" in cols:
            rkey = "log_ret"
        else:
            raise ValueError(f"missing return column {ret_col!r}; have {list(df.columns)}")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[cols[dkey]], errors="coerce"),
            "log_ret": pd.to_numeric(df[cols[rkey]], errors="coerce"),
        }
    )
    out = out.dropna(subset=["date", "log_ret"]).sort_values("date").reset_index(drop=True)
    if out["date"].duplicated().any():
        raise ValueError("duplicate dates in returns file")
    if not np.isfinite(out["log_ret"]).all():
        raise ValueError("non-finite returns")
    return out


def exceedance_times(
    df: pd.DataFrame,
    q: float = 0.95,
    side: str = "neg",
) -> tuple[np.ndarray, float]:
    """
    Event times in trading-day index units for a Hawkes process.

    For side='neg' and q=0.95, threshold is the empirical 5% left-tail quantile
    (worst days).
    """
    x = df["log_ret"].to_numpy(dtype=float)
    if side == "neg":
        thr = float(np.quantile(x, 1.0 - q))
        mask = x <= thr
    else:
        thr = float(np.quantile(x, q))
        mask = x >= thr
    t = np.flatnonzero(mask).astype(float)
    return t, thr


def mirrored_thresholds(
    r: np.ndarray,
    tail_share: float = 0.10,
    method: str = "linear",
) -> tuple[float, float]:
    """Train-only mirrored thresholds: u_L=-Q_tau(r), u_R=Q_{1-tau}(r)."""
    r = np.asarray(r, dtype=float)
    u_L = float(-np.quantile(r, tail_share, method=method))
    u_R = float(np.quantile(r, 1.0 - tail_share, method=method))
    if not (-u_R < u_L):
        raise ValueError(f"overlapping tails: u_L={u_L}, u_R={u_R}")
    return u_L, u_R


def two_tail_labels(r: np.ndarray, u_L: float, u_R: float) -> tuple[np.ndarray, np.ndarray]:
    """Strict two-tail indicators. Losses L=-r > u_L; gains r > u_R."""
    r = np.asarray(r, dtype=float)
    y_L = ((-r) > u_L).astype(float)
    y_R = (r > u_R).astype(float)
    if np.any((y_L > 0) & (y_R > 0)):
        raise ValueError("overlapping loss/gain events under strict thresholds")
    return y_L, y_R
