#!/usr/bin/env python3
"""Write one returns CSV per stock from the Zenodo deposit (financial_sector.xlsx).

Output: data/raw/longer_masi/zenodo_21879963/stocks/<TICKER>.csv with columns date, log_ret.
They are not redistributed. Prints a short quality report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEP = ROOT / "data/raw/longer_masi/zenodo_21879963"
KEEP = ["ATW", "BCP", "BOA", "CIH", "ATL"]


def main() -> None:
    sheets = pd.read_excel(DEP / "unpacked/data/financial_sector.xlsx", sheet_name=None)
    out_dir = DEP / "stocks"
    out_dir.mkdir(exist_ok=True)
    report = {}
    for name, df in sheets.items():
        df = df.rename(columns={"Date": "date", name: "log_ret"})[["date", "log_ret"]]
        df["date"] = pd.to_datetime(df["date"])
        df = df.dropna().sort_values("date")
        r = df["log_ret"].to_numpy(float)
        report[name] = {
            "n": int(len(df)),
            "start": str(df["date"].iloc[0].date()),
            "end": str(df["date"].iloc[-1].date()),
            "duplicate_dates": int(df["date"].duplicated().sum()),
            "zero_share": round(float(np.mean(r == 0.0)), 3),
            "min": round(float(r.min()), 4),
            "max": round(float(r.max()), 4),
            "kept": name in KEEP,
        }
        if name in KEEP:
            df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(k, v)


if __name__ == "__main__":
    main()
