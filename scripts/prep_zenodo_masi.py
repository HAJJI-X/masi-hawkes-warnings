#!/usr/bin/env python3
"""Build the full MASI daily return series from the Zenodo deposit (financial_sector.xlsx).

Each sheet of the deposit holds one stock and the MASI on that stock's trading days only. The series the paper
was run on (masi_log_returns_candidate.csv) is the MASI column of the ATL sheet, so it misses every
session on which AtlantaSanad did not trade (89 sessions). This script takes the union of the MASI columns
of all sheets, checks that the sheets agree on every shared date, and checks that the old series is an exact
subset.

Output: data/raw/longer_masi/zenodo_21879963/masi_log_returns_full.csv (date, masi_logret), not redistributed.
With --as-used it also writes masi_log_returns_candidate.csv, the ATL sheet MASI column that the
paper was run on, so the paper can be reproduced from the deposit alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEP = ROOT / "data/raw/longer_masi/zenodo_21879963"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-used", action="store_true", help="also write the ATL sheet series used by the AI paper")
    args = ap.parse_args()
    sheets = pd.read_excel(DEP / "unpacked/data/financial_sector.xlsx", sheet_name=None)
    if args.as_used:
        atl = sheets["ATL"][["Date", "MASI"]].dropna().rename(columns={"Date": "date", "MASI": "masi_logret"})
        atl["date"] = pd.to_datetime(atl["date"]).dt.strftime("%Y-%m-%d")
        cand = DEP / "masi_log_returns_candidate.csv"
        if cand.exists():
            old = pd.read_csv(cand)
            assert old["date"].tolist() == atl["date"].tolist() and np.array_equal(old["masi_logret"], atl["masi_logret"])
        else:
            atl.to_csv(cand, index=False)
    parts = []
    for name, df in sheets.items():
        m = df[["Date", "MASI"]].dropna().copy()
        m["Date"] = pd.to_datetime(m["Date"])
        parts.append(m)
    allm = pd.concat(parts)
    spread = allm.groupby("Date")["MASI"].agg(lambda v: v.max() - v.min())
    assert float(spread.abs().max()) < 1e-12, "sheets disagree on a MASI return"
    full = allm.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    full = full.rename(columns={"Date": "date", "MASI": "masi_logret"})
    full["date"] = full["date"].dt.strftime("%Y-%m-%d")

    old = pd.read_csv(DEP / "masi_log_returns_candidate.csv")
    merged = old.merge(full, on="date", how="left", suffixes=("_old", "_full"))
    assert merged["masi_logret_full"].notna().all(), "old series has a date missing from the union"
    assert np.allclose(merged["masi_logret_old"], merged["masi_logret_full"], atol=0, rtol=0)

    out = DEP / "masi_log_returns_full.csv"
    full.to_csv(out, index=False)
    print(f"wrote {out.relative_to(ROOT)}: {len(full)} returns, {full['date'].iloc[0]} to {full['date'].iloc[-1]}; "
          f"old series {len(old)}, added {len(full) - len(old)}")


if __name__ == "__main__":
    main()
