# Protocol

I wrote this protocol on 27 December 2026 and froze it before running the stock, ablation and extension
experiments. At that point I had already seen an earlier MASI run of the hybrid model, a one seed smoke test,
and the first MASI runs (E1 to E3), which were started the same day. So the MASI results are not fully blind.
Every change after that date is in the change log at the end, with the reason. Anything added after I had
seen the results it depends on is marked post hoc, here and in the paper.

## Data

Daily log returns from the Zenodo deposit 10.5281/zenodo.21879963 (Laabidi and ElAallaoui, CC BY-SA 4.0).
I use the MASI (3,171 returns, 2 Jan 2013 to 1 Jun 2026) and five stocks with at least 2,500 returns:
ATW, BCP, BOA, CIH and ATL. Each stock keeps its own trading calendar. BCI, WAA and CDM are left out because
their series are too short. The returns are not redistributed here.

## Target

Day t is an extreme loss day when r_t <= -u_L, where u_L is minus the tau quantile of the training returns.
The cut is set once on the training block and never moves. tau = 0.05 is the main cut and tau = 0.10 is the
robustness check. Every model forecasts p_t, the probability that day t is an extreme loss day, using only
information up to the close of day t-1.

## Splits and refits

The first 70% of each series is for training and the rest is the test block. Every model is refit on an
expanding window every 63 sessions, starting at the first test day. If the last block is shorter than
20 days it is merged into the one before it. Early stopping uses the last 20% of each training window.
The test block is never used to choose anything.

## Models

Neural arms read the last 20 sessions of r, |r| and the log 20 day RMS, plus three summaries (sum of the
last 5 and 20 returns, 60 day RMS):

    N      GRU background (32 units)
    NH_L   GRU background with a loss kernel
    NH_LR  GRU background with loss and gain kernels
    T      Transformer background (one layer, width 32, two heads)
    TH_L   Transformer background with a loss kernel
    H1     constant background with a loss kernel

All arms use p_t = 1 - exp(-eta_t) with eta_t = mu_t + A_L S_L,t + A_R S_R,t. They are trained on the full
batch Bernoulli likelihood with AdamW (learning rate 1e-3, weight decay 1e-3, kernel learning rate 0.05) for
up to 1,500 epochs, with a patience of 300 epochs on the validation loss. H1 has no patience. There are no
class weights and no recalibration.

Baselines:

    RATE     training share of extreme loss days
    LOGIT    ridge logistic regression (penalty 1) on the six summaries
    LGBM     LightGBM on the six summaries and 20 lagged returns (15 leaves, learning rate 0.05,
             up to 500 trees, at least 20 rows per leaf, early stopping on the validation slice)
    GARCH_t  GARCH(1,1) with Student t errors
    GJR_t    GJR-GARCH(1,1) with Student t errors

## Seeds

Each neural arm runs with seeds 0 to 9 and its forecast is the mean over seeds. H1 runs with three seeds
because it barely depends on the seed. I also report the spread across seeds.

## Scores and tests

The main score is the Brier score and the second is the log score. Calibration is checked with the ECE
(ten equal count bins), reliability diagrams and the Murphy decomposition. Warning quality is the share of
extreme loss days among the 20% of test days with the highest p_t, and the area under the precision recall
curve.

Pairs of models are compared with two sided Diebold-Mariano tests on daily loss differences, with a HAC
(Bartlett) variance and floor(n^(1/3)) lags. Holm correction runs inside each family of one series and one
cut. The model confidence set is computed at 90% on Brier losses, with a stationary bootstrap of 10,000
replications and block length 10.

## Hypotheses

1. On the MASI at tau = 0.05, the best neural ensemble has a lower Brier score than GARCH_t.
2. Adding the loss kernel to a neural background (NH_L against N, TH_L against T) lowers the Brier score.
3. Whatever holds for 1 and 2 on the MASI also holds on most of the five stocks.

## Exposure check (E7)

Hold the series, and stay out the next day when p_t is above the 80th percentile of the previous 252 test
day forecasts. Report total return, volatility, maximum drawdown and Sharpe ratio against buy and hold for the
best neural ensemble, GARCH_t and H1, without costs and with 10 bp per switch. This is only an illustration, since the MASI itself cannot be traded.

## Reporting

Every arm, series and cut is reported in the main text or the appendix. The ablations (E9) are reported as
ablations and were not used to pick the main model.

## Change log

27 Dec 2026. E7 now reports every signal rather than a chosen few, so no signal is picked on test results.
After a first look at the E7 table I added a placebo of 2,000 random rules with the same number of days out,
because a lower drawdown alone does not show skill.

27 Dec 2026. A run of the stocks at tau = 0.10 on the CPU was stopped after 15 minutes because it slowed the
GPU jobs. Its partial files were deleted unread.

27 Dec 2026. Added the E9 ablations on NH_L (MASI, five seeds, rolling refits, both cuts): input window 10 and
60, width 16, 64 and 128, and a half life fixed at 10 sessions. All were added before any E9 result existed.

27 Dec 2026. Added E11, a second test window, before any of its results existed. Training runs to
31 Dec 2019 and the test block runs from 2 Jan 2020 to 9 Jun 2022, the day before the main test block, so the
two windows do not overlap. It includes the COVID crash. Cuts are set on this shorter training block.

27 Dec 2026. Added E12, a pooled test across the six Moroccan series, before the stock results were read. For
each pair of models and each cut, the daily Brier differences are averaged on the dates all series share and
tested with the same Diebold-Mariano test.

27 Dec 2026, evening. Added the extension before any of its results existed.
E13 repeats the main design on 14 international indices from Zenodo 10.5281/zenodo.18190364 (CC BY 4.0).
E14 changes the target on the six Moroccan series: an extreme loss day is now r_t / s_(t-1) below the
training quantile, where s_(t-1) is the RMS of the 20 returns up to t-1. The models still read raw returns.
E15 is the conditional test of Giacomini and White with a stress dummy. E16 checks whether the highest
warnings are followed by an extreme loss day within five sessions. E13 and E14 started with five seeds to fit
the compute.

28 Dec 2026. After reading E13 and E14, I completed both to ten seeds. No conclusion changed.
Post hoc: E17, an equal weight average of GARCH_t and each neural ensemble, tested against GARCH_t. The weight
is fixed at one half.

29 Dec 2026. Ran E15 and E16 as specified on 27 Dec. Post hoc: controls for E17 (the same average with
GJR_t, LOGIT, LGBM, RATE or H1 as the partner), a direct test of network partners against LGBM and LOGIT, and
a calibration check of every average.

30 Dec 2026. The binned Murphy decomposition is replaced by its exact CORP form (Dimitriadis, Gneiting and
Jordan 2021), which needs no binning. Post hoc: 95% intervals for the pooled differences against GARCH_t.
Post hoc E18: two more baselines, an autoregressive logit in the spirit of Taylor and Yu (2016) and GARCH_t
recalibrated by a logistic map, each with its own Holm set of six pairs.

31 Dec 2026. Holm is applied separately to the Brier and the log score, which is how the analysis had always
run (22 pairs per series, cut and score). In the E17 controls, Holm now runs over every partner and both
cuts, as the paper states; before, it was reset inside each cut. One star changes (GARCH_t plus GJR_t on E13
at tau = 0.10). The GARCH_t recalibration map was fitted in sample, so I refit it on out of sample
probabilities from the last 20% of each training window. Conclusions did not change. These refits ran with
arch 8.0.0; the saved GARCH_t forecasts are from arch 9.0.0.
Known issue: the Transformer arms computed their validation loss with dropout on, because the model stays in
training mode during validation. The GRU arms and H1 have no dropout. The paper reports this, and the
Transformer arms have not been rerun yet.
Post hoc: refitting H1 on the MASI with 6,000 epochs gives the same Brier scores to five decimals, so 1,500
epochs are enough.

1 Jan 2027. The MASI series in the deposit misses 89 sessions, because it is taken from the AtlantaSanad
sheet. Post hoc: a check without refitting adds the missing days back, recomputes the labels and reruns the
tests (scripts/masi_gap_sensitivity.py). Several MASI results move close to or above 0.05, so the paper calls
them provisional. A rerun on the full series is planned.
