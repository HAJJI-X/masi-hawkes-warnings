#!/usr/bin/env python3
"""LaTeX tables for the paper, written straight from the result files.

Writes paper/tables/*.tex. No number in these tables is typed by hand.
Run after analyze_hybrid_robust.py (every series), summarize_main.py and backtest_derisk.py.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper/tables"
SERIES = {"MASI": "e1_e3_masi", "ATW": "e8_ATW", "BCP": "e8_BCP", "BOA": "e8_BOA", "CIH": "e8_CIH", "ATL": "e8_ATL"}
NAME = {"RATE": "Training rate", "LOGIT": "Logistic", "LGBM": "LightGBM", "GARCH_t": "GARCH $t$", "GJR_t": "GJR $t$",
        "N_ens": "GRU (N)", "NH_L_ens": "GRU + loss kernel (NH\\_L)", "NH_LR_ens": "GRU + both kernels (NH\\_LR)",
        "T_ens": "Transformer (T)", "TH_L_ens": "Transformer + loss kernel (TH\\_L)", "H1_ens": "Kernel only (H1)"}
SHORT = {"RATE": "Rate", "LOGIT": "Logit", "LGBM": "LightGBM", "GARCH_t": "GARCH $t$", "GJR_t": "GJR $t$",
         "N_ens": "N", "NH_L_ens": "NH\\_L", "NH_LR_ens": "NH\\_LR", "T_ens": "T", "TH_L_ens": "TH\\_L", "H1_ens": "H1"}
ORDER = list(NAME)
TAUS = ("tau0.05", "tau0.10")


def bold_min(vals):
    """Format a list of floats with the smallest in bold."""
    m = min(v for v in vals if v is not None)
    return ["" if v is None else (f"\\textbf{{{v:.4f}}}" if v == m else f"{v:.4f}") for v in vals]


def analysis(series):
    f = RES / SERIES[series] / "analysis.json"
    return json.loads(f.read_text())["results"] if f.exists() else {}


def table_masi():
    """Main MASI table: both cuts, rolling refits."""
    a = analysis("MASI")
    rows = []
    cols = {}
    for tag in TAUS:
        r = a[f"{tag}_rolling"]
        mods = r["models"]
        cols[tag] = {
            "brier": bold_min([mods[m]["brier"] if m in mods else None for m in ORDER]),
            "log": bold_min([mods[m]["log_score"] if m in mods else None for m in ORDER]),
            "ece": [f"{mods[m]['ece']:.3f}" if m in mods else "" for m in ORDER],
            # RATE is constant within each refit block, so its top 20% is decided by ties: print n/a
            "hit": ["n/a" if m == "RATE" else (f"{100 * mods[m]['top20_hit']:.1f}" if m in mods else "") for m in ORDER],
            "mcs": ["$\\checkmark$" if m in r["mcs_brier"]["included"] else "" for m in ORDER],
            "n": r["n_test"], "rate": r["event_rate"],
        }
    for i, m in enumerate(ORDER):
        cells = [NAME[m]]
        for tag in TAUS:
            c = cols[tag]
            cells += [c["brier"][i], c["log"][i], c["ece"][i], c["hit"][i], c["mcs"][i]]
        rows.append(" & ".join(cells) + " \\\\")
        if m in ("RATE", "GJR_t"):
            rows.append("\\midrule")
    c5, c10 = cols["tau0.05"], cols["tau0.10"]
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[t]
\\centering
\\caption{{Forecast performance on the MASI, {c5['n']} test days, rolling refits. Extreme loss days are {100 * c5['rate']:.1f}\\% of test days at $\\tau=0.05$ and {100 * c10['rate']:.1f}\\% at $\\tau=0.10$.
Brier and log score: lower is better, best in bold. ECE: expected calibration error. Hit: share of extreme loss days (\\%) among the 20\\% of days with the highest warning.
MCS: model kept in the 90\\% model confidence set on Brier loss. Neural and kernel rows are seed ensembles.}}
\\label{{tab:masi}}
\\setlength{{\\tabcolsep}}{{4pt}}\n\\small
\\begin{{tabular}}{{lcccccccccc}}
\\toprule
 & \\multicolumn{{5}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{5}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-6}}\\cmidrule(lr){{7-11}}
Model & Brier & Log & ECE & Hit & MCS & Brier & Log & ECE & Hit & MCS \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def table_tests():
    """Key DM tests on MASI with Holm adjusted p values, both cuts."""
    a = analysis("MASI")
    pairs = [("NH_L_ens", "GARCH_t"), ("TH_L_ens", "GARCH_t"), ("H1_ens", "GARCH_t"), ("N_ens", "GARCH_t"),
             ("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("N_ens", "H1_ens"), ("NH_L_ens", "LGBM"), ("H1_ens", "LGBM")]
    rows = []
    for A, B in pairs:
        cells = [f"{SHORT[A]} vs {SHORT[B]}"]
        for tag in TAUS:
            d = next(x for x in a[f"{tag}_rolling"]["dm"] if x["A"] == A and x["B"] == B)
            for k in ("brier", "log"):
                diff, p = d[k]["mean_diff"], d[k]["p_holm"]
                star = "$^{*}$" if p < 0.05 else ""
                cells.append(f"{1000 * diff:+.1f} ({p:.2f}){star}")
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{Diebold Mariano tests on MASI, rolling refits. Mean loss difference A minus B in units of $10^{{-3}}$ (negative favours A), with the Holm adjusted $p$ value in brackets, over the 22 pairs we test on this series, cut and score (9 shown). $^{{*}}$: $p<0.05$.}}
\\label{{tab:dm}}
\\setlength{{\\tabcolsep}}{{2pt}}
\\footnotesize
\\begin{{tabular}}{{lcccc}}
\\toprule
 & \\multicolumn{{2}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{2}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
A vs B & Brier & Log & Brier & Log \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_series():
    """Brier skill against the training rate on every series, plus the MCS winner count."""
    models = ["GARCH_t", "GJR_t", "LGBM", "N_ens", "NH_L_ens", "T_ens", "TH_L_ens", "H1_ens"]
    blocks = []
    for tag in TAUS:
        lines = []
        for m in models:
            cells = [SHORT[m]]
            for s in SERIES:
                r = analysis(s).get(f"{tag}_rolling")
                if not r:
                    cells.append("")
                    continue
                sk = 100 * (1 - r["models"][m]["brier"] / r["models"]["RATE"]["brier"])
                mark = "$^{\\dagger}$" if m in r["mcs_brier"]["included"] else ""
                cells.append(f"{sk:.1f}{mark}")
            lines.append(" & ".join(cells) + " \\\\")
        rates = []
        for s in SERIES:
            r = analysis(s).get(f"{tag}_rolling")
            rates.append(f"{100 * r['event_rate']:.1f}" if r else "")
        lines.append("\\midrule")
        lines.append("Extreme loss days (\\%) & " + " & ".join(rates) + " \\\\")
        tau = tag.replace("tau", "")
        blocks.append(f"\\multicolumn{{7}}{{l}}{{$\\tau={float(tau):.2f}$}} \\\\\n\\midrule\n" + "\n".join(lines))
    body = "\n\\midrule\n".join(blocks)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{Brier skill (\\%) against the training rate on every series, rolling refits. Higher is better. $^{{\\dagger}}$: in the 90\\% model confidence set.}}
\\label{{tab:series}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{lcccccc}}
\\toprule
Model & {" & ".join(SERIES)} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_e9():
    f = RES / "summary.json"
    e9 = json.loads(f.read_text()).get("e9", {}) if f.exists() else {}
    label = {"main": "Main (20, 32, learned $H$)", "seq10": "Window 10", "seq60": "Window 60",
             "hid16": "Width 16", "hid64": "Width 64", "hid128": "Width 128", "fixedH": "Half life fixed at 10"}
    rows = []
    for v, lab in label.items():
        cells = [lab]
        for tag in TAUS:
            d = e9.get(f"{v}|{tag}")
            if d is None:
                cells += ["", ""]
            elif v == "main":
                cells += [f"{d['brier']:.4f}", ""]
            else:
                cells += [f"{d['brier']:.4f}", f"{1000 * d['diff']:+.2f} ({d['p']:.2f})"]
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{Ablations of the GRU with loss kernel on MASI: five seed ensembles, rolling refits. The main setting uses an input window of 20 sessions, width 32 and a learned half life $H$. Diff: Brier difference against the main setting in units of $10^{{-3}}$, with the uncorrected Diebold Mariano $p$ value.}}
\\label{{tab:e9}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{lcccc}}
\\toprule
 & \\multicolumn{{2}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{2}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
Variant & Brier & Diff & Brier & Diff \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_derisk():
    """E7 on MASI at both cuts: no costs, with the random placebo, and with 10 bp costs."""
    d = json.loads((RES / "e1_e3_masi/derisk.json").read_text())
    sig = ["GARCH_t", "GJR_t", "LGBM", "LOGIT", "N_ens", "NH_L_ens", "T_ens", "TH_L_ens", "H1_ens"]
    rows = []
    bh = d["tau0.05"]["buy_and_hold"]
    rows.append(f"Buy and hold & {100 * bh['max_drawdown']:.1f} & {bh['sharpe']:.2f} & & {100 * bh['max_drawdown']:.1f} & {bh['sharpe']:.2f} & \\\\")
    rows.append("\\midrule")
    for s in sig:
        cells = [SHORT[s]]
        for tag in TAUS:
            v, c = d[tag][s], d[tag][s + "_cost10bp"]
            cells += [f"{100 * v['max_drawdown']:.1f}", f"{v['sharpe']:.2f} / {c['sharpe']:.2f}",
                      f"{100 * v['placebo_sharpe_beaten']:.0f}"]
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{Exposure cut check on MASI over the test block. The rule stays out on days whose warning is above the 80th percentile of the previous 252 warnings.
DD: maximum drawdown (\\%). Sharpe without costs / with 10 bp per switch. Rand: share (\\%) of 2,000 random rules with the same number of days out that the signal beats on Sharpe.}}
\\label{{tab:derisk}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{lcccccc}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{3}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
Signal & DD & Sharpe & Rand & DD & Sharpe & Rand \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_pooled():
    """E12: pooled DM across the six series, main window and second window side by side."""
    win = {}
    for w in ("main", "w2"):
        f = RES / f"pooled_{w}.json"
        if f.exists() and json.loads(f.read_text()):
            win[w] = json.loads(f.read_text())
    if "main" not in win:
        raise FileNotFoundError("pooled_main.json")
    pairs = [(r["A"], r["B"]) for r in win["main"]["tau0.10"]]
    cols = [(w, t) for w in ("main", "w2") if w in win for t in TAUS]
    rows = []
    for A, B in pairs:
        cells = [f"{SHORT[A]} vs {SHORT[B]}"]
        for w, t in cols:
            r = next(x for x in win[w][t] if x["A"] == A and x["B"] == B)
            star = "$^{*}$" if r["p_holm"] < 0.05 else ""
            cells.append(f"{1000 * r['mean_diff']:+.1f}{star} ({r['series_favour_A']})")
        rows.append(" & ".join(cells) + " \\\\")
    head = " & ".join(f"{'Main' if w == 'main' else 'Second'} $\\tau={float(t[3:]):.2f}$" for w, t in cols)
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[t]
\\centering
\\caption{{Pooled test over the six series in the main test window (June 2022 to June 2026) and the second window (January 2020 to June 2022). Mean daily Brier difference A minus B in units of $10^{{-3}}$, averaged across series on shared dates (negative favours A).
$^{{*}}$: Holm adjusted Diebold Mariano $p<0.05$. In brackets: number of series where A has the lower Brier score.}}
\\label{{tab:pooled}}
\\setlength{{\\tabcolsep}}{{6pt}}
\\small
\\begin{{tabular}}{{l{"c" * len(cols)}}}
\\toprule
A vs B & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


WINDOWS = [("main", "Main"), ("w2", "Second"), ("e14", "E14"), ("e13", "E13")]


def table_pooled_all():
    """Pooled DM for the four designs: Moroccan main and second window, E14 and the 14 international indices."""
    win = {w: json.loads((RES / f"pooled_{w}.json").read_text()) for w, _ in WINDOWS}
    pairs = [("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("NH_L_ens", "GARCH_t"), ("TH_L_ens", "GARCH_t"),
             ("N_ens", "GARCH_t"), ("T_ens", "GARCH_t"), ("H1_ens", "GARCH_t"), ("NH_L_ens", "LGBM"),
             ("N_ens", "H1_ens")]
    rows = []
    for A, B in pairs:
        cells = [f"{SHORT[A]} vs {SHORT[B]}"]
        for t in TAUS:
            for w, _ in WINDOWS:
                r = next(x for x in win[w][t] if x["A"] == A and x["B"] == B)
                star = "$^{*}$" if r["p_holm"] < 0.05 else ""
                cells.append(f"{1000 * r['mean_diff']:+.1f}{star} ({r['series_favour_A']}/{r['n_series']})")
        rows.append(" & ".join(cells) + " \\\\")
    days = {w: win[w]["tau0.10"][0]["n_days"] for w, _ in WINDOWS}
    head = " & ".join(lab for _ in TAUS for _, lab in WINDOWS)
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[t]
\\centering
\\caption{{Pooled Diebold Mariano tests. Mean daily Brier difference A minus B in units of $10^{{-3}}$, averaged across series on the dates they share (negative favours A).
$^{{*}}$: Holm adjusted $p<0.05$ over the 11 pairs of each design and cut (9 shown). In brackets: series where A has the lower Brier score, counted on the shared dates.
Main: six Moroccan series, June 2022 to June 2026 ({days['main']} shared days). Second: the same series, January 2020 to June 2022 ({days['w2']}).
E14: volatility adjusted extreme loss days, main window ({days['e14']}). E13: 14 international indices, last 30\\% of each series ({days['e13']}).}}
\\label{{tab:pooled}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{l{"c" * 8}}}
\\toprule
 & \\multicolumn{{4}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{4}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}
A vs B & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def table_combo():
    """E17 with controls: 0.5 GARCH_t + 0.5 partner against GARCH_t, pooled, four designs, both cuts."""
    win = {w: json.loads((RES / f"combo_checks_{w}.json").read_text())["pooled"] for w, _ in WINDOWS}
    partners = ["N_ens", "NH_L_ens", "T_ens", "TH_L_ens", "H1_ens", "LGBM", "LOGIT", "GJR_t", "RATE"]
    rows = []
    for x in partners:
        cells = [SHORT[x]]
        for t in TAUS:
            for w, _ in WINDOWS:
                r = next(z for z in win[w] if z["partner"] == x and z["tau"] == t)
                star = "$^{*}$" if r["p_holm"] < 0.05 else ""
                cells.append(f"{1000 * r['mean_diff']:+.1f}{star} ({r['series_favour_combo']})")
        rows.append(" & ".join(cells) + " \\\\")
        if x == "TH_L_ens":
            rows.append("\\midrule")
    head = " & ".join(lab for _ in TAUS for _, lab in WINDOWS)
    body = "\n".join(rows)
    return f"""\\begin{{table*}}[t]
\\centering
\\caption{{Equal weight combination 0.5 GARCH $t$ + 0.5 partner against GARCH $t$ alone (post hoc). Mean pooled Brier difference in units of $10^{{-3}}$ (negative favours the combination).
$^{{*}}$: Holm adjusted $p<0.05$ over all partners and both cuts within a design. In brackets: series where the combination has the lower Brier score (out of 6, or 14 for E13).
Rows above the line use a neural partner, rows below a kernel or econometric partner.}}
\\label{{tab:combo}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{l{"c" * 8}}}
\\toprule
 & \\multicolumn{{4}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{4}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}
Partner & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def table_week():
    """E16 at tau 0.10: mean week ahead hit rate of the top 20% warning days, four designs."""
    win = {w: json.loads((RES / f"e16_week_{w}.json").read_text())["summary"] for w, _ in WINDOWS}
    models = ["GARCH_t", "GJR_t", "LGBM", "H1_ens", "N_ens", "NH_L_ens", "T_ens", "TH_L_ens"]
    rows = []
    base = []
    for w, _ in WINDOWS:
        base.append(f"{100 * next(z for z in win[w] if z['tau'] == 'tau0.10')['mean_base']:.1f}")
    rows.append("All days & " + " & ".join(base) + " \\\\")
    rows.append("\\midrule")
    for m in models:
        cells = [SHORT[m]]
        for w, _ in WINDOWS:
            r = next(z for z in win[w] if z["tau"] == "tau0.10" and z["model"] == m)
            mark = "" if m == "GARCH_t" else f" ({r['beats_garch']})"
            cells.append(f"{100 * r['mean_hit']:.1f}{mark}")
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{Week ahead use of the daily warnings at $\\tau=0.10$. Share (\\%) of the 20\\% highest warning days followed by at least one extreme loss day in the five sessions starting that day, averaged over series.
In brackets: series where the model beats GARCH $t$ (out of 6, or 14 for E13).}}
\\label{{tab:week}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{lcccc}}
\\toprule
Model & {" & ".join(lab for _, lab in WINDOWS)} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


EXT = {"E14": [("MASI", "e14_MASI"), ("ATW", "e14_ATW"), ("BCP", "e14_BCP"), ("BOA", "e14_BOA"), ("CIH", "e14_CIH"),
               ("ATL", "e14_ATL")],
       "E13 emerging": [(s, f"e13_{s}") for s in ("BVSP", "MERV", "MXX", "KS11", "TWII", "HSI", "SZSE")],
       "E13 developed": [(s, f"e13_{s}") for s in ("GSPC", "FTSE", "GDAXI", "FCHI", "IBEX", "N225", "AORD")]}


def table_ext_grid():
    """Appendix: sign and Holm grid for all 20 extension series, both cuts."""
    pairs = [("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("H1_ens", "GARCH_t"), ("NH_L_ens", "GARCH_t"),
             ("TH_L_ens", "GARCH_t")]
    blocks = []
    for lab, ser in EXT.items():
        lines = []
        for s, d in ser:
            a = json.loads((RES / d / "analysis.json").read_text())["results"]
            cells = [s.replace("SZSE", "SZSE")]
            for t in TAUS:
                r = a[f"{t}_rolling"]
                cells.append(f"{100 * r['event_rate']:.1f}")
                for A, B in pairs:
                    x = next(z for z in r["dm"] if z["A"] == A and z["B"] == B)["brier"]
                    sign = "+" if x["mean_diff"] < 0 else "$-$"
                    cells.append(sign + ("$^{*}$" if x["p_holm"] < 0.05 else ""))
            lines.append(" & ".join(cells) + " \\\\")
        blocks.append(f"\\multicolumn{{13}}{{l}}{{\\emph{{{lab}}}}} \\\\\n" + "\n".join(lines))
    body = "\n\\midrule\n".join(blocks)
    ph = " & ".join(f"{SHORT[A]}/{SHORT[B]}".replace("GARCH $t$", "G") for A, B in pairs)
    return f"""\\begin{{table*}}[t]
\\centering
\\caption{{Extension series, one row each. Ext.: extreme loss days (\\%) in the test block. For each pair A/B, $+$ means A has the lower Brier score and $-$ the higher; $^{{*}}$: Holm adjusted Diebold Mariano $p<0.05$ over the 22 pairs of the series and cut. Signs use the full test block of each series. G: GARCH $t$.}}
\\label{{tab:grid}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{lcccccccccccc}}
\\toprule
 & \\multicolumn{{6}}{{c}}{{$\\tau=0.05$}} & \\multicolumn{{6}}{{c}}{{$\\tau=0.10$}} \\\\
\\cmidrule(lr){{2-7}}\\cmidrule(lr){{8-13}}
Series & Ext. & {ph} & Ext. & {ph} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def derived_counts():
    """Counts quoted in the prose for the extension, written to derived_ext.json so the audit can trace them."""
    out = {}
    pairs = [("NH_L_ens", "N_ens"), ("TH_L_ens", "T_ens"), ("H1_ens", "GARCH_t"), ("NH_L_ens", "GARCH_t"),
             ("TH_L_ens", "GARCH_t"), ("N_ens", "GARCH_t"), ("T_ens", "GARCH_t"), ("NH_L_ens", "LGBM")]
    for lab, ser in EXT.items():
        for t in TAUS:
            for A, B in pairs:
                lower = sig_a = sig_b = 0
                for s, d in ser:
                    r = json.loads((RES / d / "analysis.json").read_text())["results"][f"{t}_rolling"]
                    x = next(z for z in r["dm"] if z["A"] == A and z["B"] == B)["brier"]
                    lower += x["mean_diff"] < 0
                    sig_a += x["mean_diff"] < 0 and x["p_holm"] < 0.05
                    sig_b += x["mean_diff"] > 0 and x["p_holm"] < 0.05
                out[f"{lab}|{t}|{A}|{B}"] = {"A_lower": int(lower), "A_sig_better": int(sig_a),
                                             "B_sig_better": int(sig_b), "n": len(ser)}
    # any arm significantly better than GARCH_t on any extension series
    beats = []
    for lab, ser in EXT.items():
        for s, d in ser:
            res = json.loads((RES / d / "analysis.json").read_text())["results"]
            for t in TAUS:
                for z in res[f"{t}_rolling"]["dm"]:
                    if z["B"] == "GARCH_t" and z["brier"]["mean_diff"] < 0 and z["brier"]["p_holm"] < 0.05:
                        beats.append(f"{s}|{t}|{z['A']}")
    out["beats_garch_holm"] = beats
    (RES / "derived_ext.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    derived_counts()
    for name, fn in [("masi", table_masi), ("dm", table_tests), ("series", table_series),
                     ("e9", table_e9), ("derisk", table_derisk), ("pooled", table_pooled_all),
                     ("combo", table_combo), ("week", table_week), ("grid", table_ext_grid)]:
        try:
            (OUT / f"{name}.tex").write_text(fn())
            print("wrote", name)
        except (KeyError, FileNotFoundError, StopIteration) as e:
            print("skipped", name, "missing", e)


if __name__ == "__main__":
    main()
