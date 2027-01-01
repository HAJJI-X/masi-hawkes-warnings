#!/usr/bin/env python3
"""Figures for the paper. Reads results/ and writes PDFs to
paper/figures/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "paper/figures"
SERIES = ["e1_e3_masi", "e8_ATW", "e8_BCP", "e8_BOA", "e8_CIH", "e8_ATL"]
LABEL = {"e1_e3_masi": "MASI", "e8_ATW": "ATW", "e8_BCP": "BCP", "e8_BOA": "BOA", "e8_CIH": "CIH", "e8_ATL": "ATL"}
SHOW = {"GARCH_t": ("GARCH t", "#555555", "s"), "LGBM": ("LightGBM", "#999999", "D"),
        "N_ens": ("GRU", "#4c72b0", "o"), "NH_L_ens": ("GRU + kernel", "#1f3d7a", "o"),
        "T_ens": ("Transformer", "#dd8452", "^"), "TH_L_ens": ("Transformer + kernel", "#a0522d", "^"),
        "H1_ens": ("Kernel only", "#c44e52", "v")}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def ensemble(raw, tag, arm):
    fs = sorted(raw.glob(f"{tag}_rolling_{arm}_s*.npz"))
    return np.mean([np.load(f)["p"] for f in fs], axis=0) if fs else None


def signal(raw, tag, name):
    if name.endswith("_ens"):
        return ensemble(raw, tag, name[:-4])
    f = raw / f"{tag}_{name}.npy"
    return np.load(f) if f.exists() else None


def fig_reliability(tag="tau0.05"):
    run = RES / "e1_e3_masi"
    a = json.loads((run / "analysis.json").read_text())["results"][f"{tag}_rolling"]["models"]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.plot([0, 0.35], [0, 0.35], color="#bbbbbb", lw=0.8, ls="--")
    for k in ["GARCH_t", "LGBM", "NH_L_ens", "H1_ens"]:
        rel = np.asarray(a[k]["reliability"])
        lab, col, mk = SHOW[k]
        ax.plot(rel[:, 0], rel[:, 1], marker=mk, ms=3, lw=1, color=col, label=f"{lab} (ECE {a[k]['ece']:.3f})")
    ax.set_xlabel("Mean forecast in bin")
    ax.set_ylabel("Share of extreme loss days in bin")
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / f"reliability_masi_{tag}.pdf")
    plt.close(fig)


def fig_case(tag="tau0.05", start="2024-09-01", end="2024-11-30"):
    raw = RES / "e1_e3_masi/raw"
    d = np.load(raw / "dates.npy").astype("datetime64[D]")
    y = np.load(raw / f"{tag}_y.npy")
    m = (d >= np.datetime64(start)) & (d <= np.datetime64(end))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for k in ["GARCH_t", "NH_L_ens", "H1_ens"]:
        p = signal(raw, tag, k)
        lab, col, _ = SHOW[k]
        ax.plot(d[m], p[m], lw=1.1, color=col, label=lab, ls="--" if k == "GARCH_t" else "-")
    bad = m & (y > 0)
    ax.scatter(d[bad], np.full(bad.sum(), 0.005), color="#c00000", s=10, zorder=5, label="Extreme loss day")
    ax.set_ylabel("Probability of an extreme loss day")
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    import matplotlib.dates as mdates

    ax.set_xlim(np.datetime64(start), np.datetime64(end))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    fig.savefig(FIG / f"case_oct2024_{tag}.pdf")
    plt.close(fig)
    return {k: {str(dd): float(pp) for dd, pp in zip(d[m], signal(raw, tag, k)[m])}
            for k in ("NH_L_ens", "H1_ens", "GARCH_t")}


def fig_skill(tag="tau0.05"):
    """Brier skill against the training rate, per series and model."""
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    names = ["GARCH_t", "LGBM", "N_ens", "NH_L_ens", "T_ens", "TH_L_ens", "H1_ens"]
    rows = []
    for i, s in enumerate(SERIES):
        f = RES / s / "analysis.json"
        if not f.exists():
            continue
        mods = json.loads(f.read_text())["results"][f"{tag}_rolling"]["models"]
        base = mods["RATE"]["brier"]
        for j, k in enumerate(names):
            if k in mods:
                sk = 1 - mods[k]["brier"] / base
                lab, col, mk = SHOW[k]
                ax.scatter(i + (j - 3) * 0.09, 100 * sk, color=col, marker=mk, s=12, label=lab if i == 0 else None)
                rows.append((s, k, sk))
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(len(SERIES)), [LABEL[s] for s in SERIES])
    ax.set_ylabel("Brier skill against training rate (%)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"skill_all_{tag}.pdf")
    plt.close(fig)
    return rows


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    for tag in ("tau0.05", "tau0.10"):
        fig_reliability(tag)
        out[f"case_{tag}"] = fig_case(tag)
        out[f"skill_{tag}"] = fig_skill(tag)
    (FIG / "figure_data.json").write_text(json.dumps(out, indent=2, default=str))
    print(sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
