#!/usr/bin/env python3
"""E13 data: one returns CSV per international index from Zenodo 10.5281/zenodo.18190364 (CC BY 4.0).

Output: data/raw/intl_zenodo_18190364/indices/<NAME>.csv with columns date, log_ret (log of Close).
Days with a missing or non positive close are dropped. Prints a quality report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEP = ROOT / "data/raw/intl_zenodo_18190364"
INDICES = {"BVSP": "emerging", "MERV": "emerging", "MXX": "emerging", "KS11": "emerging", "TWII": "emerging",
           "HSI": "emerging", "399001.SZ": "emerging", "GSPC": "developed", "FTSE": "developed",
           "GDAXI": "developed", "FCHI": "developed", "IBEX": "developed", "N225": "developed", "AORD": "developed"}


def safe(name: str) -> str:
    return "SZSE" if name == "399001.SZ" else name


def main() -> None:
    out = DEP / "indices"
    out.mkdir(exist_ok=True)
    report = {}
    for name, group in INDICES.items():
        f = next(DEP.glob(f"unpacked/**/{name}.parquet"))
        d = pd.read_parquet(f)[["Date", "Close"]].dropna()
        d["Date"] = pd.to_datetime(d["Date"])
        d = d[d["Close"] > 0].sort_values("Date").drop_duplicates("Date")
        r = np.log(d["Close"]).diff()
        df = pd.DataFrame({"date": d["Date"].dt.strftime("%Y-%m-%d"), "log_ret": r}).dropna()
        df.to_csv(out / f"{safe(name)}.csv", index=False)
        x = df["log_ret"].to_numpy()
        report[safe(name)] = {"ticker": name, "group": group, "n": int(len(df)), "start": df["date"].iloc[0],
                              "end": df["date"].iloc[-1], "zero_share": round(float(np.mean(x == 0)), 4),
                              "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)}
    (out / "quality_report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(k, v)


if __name__ == "__main__":
    main()
