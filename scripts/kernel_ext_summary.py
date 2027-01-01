#!/usr/bin/env python3
"""Range of learned kernel half lives and loss amplitudes over the extension series. Writes kernel_ext.json."""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
GROUPS = {"e13": sorted(RES.glob("e13_*/analysis.json")), "e14": sorted(RES.glob("e14_*/analysis.json"))}
out = {}
for g, files in GROUPS.items():
    for tag in ("tau0.05", "tau0.10"):
        for arm in ("H1", "NH_L", "TH_L"):
            hl, al = [], []
            for f in files:
                k = json.loads(f.read_text())["results"][f"{tag}_rolling"]["kernel"].get(arm)
                if k:
                    hl.append(k["half_life_median"])
                    al.append(k["A_L_median"])
            out[f"{g}|{tag}|{arm}"] = {"half_life_min": min(hl), "half_life_max": max(hl),
                                       "half_life_median": float(np.median(hl)), "A_L_min": min(al),
                                       "A_L_max": max(al), "A_L_median": float(np.median(al)), "n": len(hl)}
(RES / "kernel_ext.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {a: round(b, 2) for a, b in v.items()})
