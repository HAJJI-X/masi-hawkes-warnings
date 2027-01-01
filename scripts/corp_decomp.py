"""Exact CORP Brier decomposition (Dimitriadis, Gneiting and Jordan 2021), shared by the analysis scripts."""

import numpy as np


def pav(p, y):
    """Isotonic regression of y on p (pool adjacent violators). Equal p values are pooled first, as in CORP."""
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    vals, wts, cnt = [], [], []
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        vals.append(ys[i:j + 1].mean())
        wts.append(j - i + 1)
        cnt.append(j - i + 1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w, c = wts[-2] + wts[-1], cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v], [w], [c]
        i = j + 1
    fit = np.repeat(vals, cnt)
    out = np.empty_like(fit)
    out[order] = fit
    return out


def corp(p, y):
    """CORP Brier decomposition (Dimitriadis, Gneiting and Jordan 2021): Brier = MCB - DSC + UNC, exact."""
    rec = pav(p, y)
    bs = float(np.mean((p - y) ** 2))
    bs_rec = float(np.mean((rec - y) ** 2))
    unc = float(np.mean((y.mean() - y) ** 2))
    return {"brier": bs, "miscalibration": bs - bs_rec, "discrimination": unc - bs_rec, "uncertainty": unc}
