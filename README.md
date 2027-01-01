# Neural Networks and Hawkes Kernels for Day-Ahead Extreme Loss Probabilities

Code and results for my paper *Neural Networks and Hawkes Kernels for Day-Ahead Extreme Loss Probabilities:
Evidence from the Moroccan Stock Market* (Jihad El Hajji Anouar, Al Akhawayn University in Ifrane).

## What the paper does

Large daily losses on stock markets tend to come in clusters. The paper asks two questions. Does a small
neural network get better at forecasting tomorrow's extreme loss probability when it is given a Hawkes
kernel, a term that raises the risk after each recent loss and lets it fade? And does either model beat a
GARCH model on the same target?

I compare six arms (a GRU or Transformer background, with or without the kernel, plus a kernel only arm)
with five baselines: the training event rate, ridge logistic regression, LightGBM, GARCH(1,1) and
GJR-GARCH(1,1). Every model is refit each quarter and every network is averaged over ten seeds. Forecasts
are scored with the Brier and log scores and compared with Diebold-Mariano tests and Holm correction.
The data are the MASI index and five Moroccan stocks, then 14 international indices.

Results in short. At the main 5% cut no network or kernel arm is significantly different from GARCH on any
Moroccan series. At the 10% cut the kernel helps both networks in a pooled test on the Moroccan series, but
the MASI series used here misses 89 trading sessions, so those MASI results are provisional. On the
international indices, and once losses are scaled by recent volatility, nothing beats GARCH and the kernel
adds nothing.

## Layout

| Path | Content |
|---|---|
| src/models/hybrid_neural.py | Neural background (GRU or Transformer) with an optional daily Hawkes kernel |
| src/models/garch_fit.py, src/data/returns.py | GARCH fits, data loading and training cuts |
| scripts/run_hybrid_robust.py | Trains every arm and baseline on one return series |
| scripts/analyze_hybrid_robust.py | Scores, Diebold-Mariano tests, model confidence set, calibration |
| scripts/ (others) | Pooled tests, robustness checks, extra baselines, tables and figures |
| scripts/launchers/ | The exact commands used for each batch of runs |
| tests/ | Unit tests |
| results/ | Scores and tests per series (analysis.json) and run settings (meta.json) |
| PROTOCOL.md | The protocol I froze before the main runs, with a dated change log |

The experiment labels (E1 to E18) in file names and scripts follow PROTOCOL.md.

## Running the code

You need Python 3.12. Versions are pinned in requirements.txt.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q tests

Download the two Zenodo deposits listed under Data and unpack them into
data/raw/longer_masi/zenodo_21879963/unpacked/ and data/raw/intl_zenodo_18190364/unpacked/. Then build the inputs:

    python scripts/prep_zenodo_masi.py --as-used
    python scripts/prep_zenodo_stocks.py
    python scripts/prep_intl_indices.py

Train and score the main MASI run (a GPU helps; the analysis runs fine on a CPU):

    python scripts/run_hybrid_robust.py --out results/e1_e3_masi
    python scripts/analyze_hybrid_robust.py results/e1_e3_masi

The stock, ablation, second window and extension runs are in scripts/launchers/. After they finish,
scripts/make_tables.py and scripts/make_figures.py rebuild the paper tables and figures from results/.
Each fit is saved separately, so a stopped run picks up where it left off.

## Data

MASI and stock returns: Zenodo 10.5281/zenodo.21879963 (Laabidi and ElAallaoui, CC BY-SA 4.0).
International index closes: Zenodo 10.5281/zenodo.18190364 (Garcia Figal, CC BY 4.0).
Neither is redistributed here.

## Citation

    @unpublished{elhajjianouar2027neuralhawkes,
      author = {El Hajji Anouar, Jihad},
      title  = {Neural Networks and Hawkes Kernels for Day-Ahead Extreme Loss Probabilities:
                Evidence from the Moroccan Stock Market},
      note   = {Manuscript under review},
      year   = {2027}}

## Acknowledgement

I thank Pr. Amine Amar (Al Akhawayn University in Ifrane) for his supervision and guidance on the
stochastic methodology.

## License

Code under the MIT License (see LICENSE). Result files derived from the data are under CC BY-SA 4.0.
