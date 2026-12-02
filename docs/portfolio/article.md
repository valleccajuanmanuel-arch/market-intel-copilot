# Testing whether news sentiment forecasts volatility: a negative result

## Result

I tested whether news sentiment, measured with FinBERT, improves next-day volatility forecasts
beyond what price history already provides. It does not, and three numbers carry the finding.

A persistence baseline — tomorrow's volatility equals today's — scores an out-of-sample
R² of **0.8061**, a figure that is largely window overlap rather than skill, as the robustness
section below shows. The best model that includes sentiment scores **0.7403**. In permutation
importance, five-day return volatility is worth **0.5558** and the strongest FinBERT feature is
worth **0.0014**: a factor of 408. Across six expanding walk-forward folds, adding the FinBERT
block changes R² by **−0.0016** on average and helps in **three of six** folds.

I then tried to break that conclusion in three more asset universes. It held.

## Why the hypothesis was reasonable

Volatility responds to information arrival, and news is the cheapest high-frequency proxy for it.
Antweiler and Frank (2004) found that message-board text predicts volatility, with a significant
but economically small effect on returns. FinBERT reads financial prose, and a non-linear model
should recover what simple correlations miss. The reasoning is sound. It is also wrong, and the
interesting part is why.

## Data and point-in-time discipline

The price panel holds **9,633** daily observations for WTI, Brent and Henry Hub. The news corpus
holds **45,834** unique articles, mapped to **84,692** article-asset rows since one
article can touch several contracts. The modelling window runs **2020-01-02** to **2026-06-19**,
bounded by corpus availability.

Four cleaning decisions do most of the work against look-ahead bias:

- **No forward-fill.** Assets trade on different calendars, so I leave a gap where an asset did
  not trade. Filling it manufactures returns of exactly zero, which flatters any volatility model.
- **Log returns on the native series,** computed between consecutive real observations before the
  window is trimmed, so the first return uses a true prior close rather than a boundary NaN.
- **Non-positive prices kept, not repaired.** WTI settled negative in April 2020. The log of a
  negative ratio is undefined, so the return becomes NaN while the price survives.
- **Outliers flagged, never dropped.** In a volatility study, discarding the large moves removes
  the phenomenon.

Features are built at day *t*, the target is the volatility of daily returns at *t+1*, and no normalization is
fitted across the full sample.

![Pipeline architecture](figures/01_architecture.png)

*The pipeline end to end, with the volume at each stage. Blue badges mark where point-in-time
discipline is enforced.*

## Experimental design

The feature matrix has **4,335** rows and **12** features, entering in four nested blocks so each
block's marginal contribution is isolated: **M0** price only; **M1** adds daily article count;
**M2** adds the news vendor's own sentiment score; **M3** adds FinBERT polarity, dispersion and a
positive-minus-negative ratio.

The model is a histogram gradient-boosting regressor, fixed across specifications. The
split is temporal: training ends 2024-06-01, giving **2,965** training and **1,370** test rows. I
avoid random cross-validation: shuffling a time series puts future observations into training.

A single split can be lucky, so I repeat the ablation over six expanding folds, each testing the
six months after a cut date. If a block carries signal, its delta should be positive in most
folds, not merely on average across one split.

## Results

![Persistence versus models](figures/02_persistence_vs_models.png)

*Out-of-sample R² on next-day volatility of daily returns. The trivial baseline beats every model.*

No specification beats persistence. M3 is the best of the four at 0.7403, and adding FinBERT to M2
raises R² by 0.0102 on this split — the only positive block delta.

![Permutation importance](figures/03_permutation_importance_log.png)

*Permutation importance on a symmetric log scale, needed because three features have negative
importance and a plain log scale cannot display them.*

The model barely uses the sentiment block. News volume and the vendor sentiment score carry
*negative* importance: shuffling them improves out-of-sample fit.

![Walk-forward by fold](figures/04_walkforward_by_fold.png)

*ΔR² from adding FinBERT, fold by fold. The sign alternates.*

The +0.0102 does not survive. Fold by fold the delta is −0.0025, +0.0039, −0.0078, −0.0066,
+0.0007, +0.0029: mean −0.0016, positive in three of six folds. That is a coin flip.

Level may be the wrong target, so I also tested jumps — next-day absolute returns in the top
decile, threshold estimated on training data only. Here the models do separate from the baseline:
ROC-AUC rises from 0.6984 for ranking by today's volatility to 0.7384 with news volume and 0.7524
with FinBERT. The walk-forward again disagrees. Across five usable folds — one dropped for having
nine positive cases, below the minimum of ten — the news block averages +0.0094 AUC, positive in
three of five, while FinBERT alone averages −0.0071, positive in two.

## Generalization test

A negative result from one asset class is an anecdote. To make it an experiment, I rebuilt the
pipeline for three equity universes of six tickers each — technology, biotechnology and financials
— seeking the sector where the hypothesis had the best chance.

![Sector generalization](figures/05_sector_generalization.png)

*Per-fold FinBERT delta in every universe where the block could be isolated. One dot per fold.*

Technology was the obvious candidate: heavy retail attention, narrative-driven pricing, dense
coverage. Biotechnology was the second, because binary regulatory events are the case where a
headline should carry information a price series does not. FinBERT wins **one of six** folds in
technology and **one of six** in biotechnology.

Measuring this properly surfaced something worth reporting. The energy and sector
experiments used different estimators — pooled ROC-AUC against macro-AUC, which averages per asset
because the jump threshold is per asset. Recomputing energy with the sector estimator moves its
mean FinBERT delta from −0.0071 to **+0.0037**, while the fold count stays at two of five. The sign
of the mean depends on how per-asset scores are averaged. An effect that flips sign with the
averaging method, and wins a minority of folds everywhere, is noise.

The financials basket is absent here: its news corpus was never downloaded and the subscription
has lapsed. Its price, volume and vendor-sentiment blocks are reported; the FinBERT block does not
exist, and I will not estimate it.

## Why it fails

The failure is structural, not an implementation defect. Volatility is dominated by its own
persistence, which sets a baseline a small marginal effect cannot clear. At daily frequency news is
contemporaneous with price, not ahead of it — Busse and Green (2002) document analyst commentary
priced within about a minute, so by the close the day's tone is already in. For event-driven assets
the news *is* the shock: a trial result moves a biotechnology stock when it prints. Tone and
magnitude are misaligned, since polarity is directional and volatility is not. And FinBERT returns
one polarity per document, discarding the structure that varies between them.

## What survives

News volume, not tone, is the only block with a forward-looking signal, and only in financials
(+0.0315 macro-AUC, three of five folds). I treat it as a descriptor of attention, not a predictor.
Recent work locates the remaining predictability within roughly fifteen minutes of release, which
a daily study cannot reach.

## Robustness: removing the window overlap

The published target carries an artefact. Next-day volatility is a five-day rolling standard
deviation, and so is the feature it is predicted from. They share four of their five days. The
persistence baseline's R² of 0.8061 is therefore largely window accounting: four fifths of the
quantity being predicted is already observed when the prediction is made. It is the right number
for the target as defined, and a poor description of forecasting skill.

That matters for the conclusion rather than just for the presentation. A baseline inflated by
overlap leaves a small residual, and a small residual is exactly where a real but modest signal
would hide.

So I rebuilt the test on two targets with no overlap: the squared return of the next day, and the
sum of squared returns over the next five days. Both are in variance units, which allows QLIKE,
the loss proper to variance forecasts. The baseline became a HAR in logs, positive by
construction, because an ordinary least-squares HAR in levels returns negative variance forecasts
and QLIKE is undefined there. The test is Diebold-Mariano with Newey-West; the decision rule is an
equivalence test against a bound of 0.0044 QLIKE, the loss of a forecast carrying a constant 10%
proportional error in variance. All of it was pre-registered and committed before any model ran.

![Robustness forest plot](figures/06_robustness_forest.png)

*90% intervals for the QLIKE gain from adding FinBERT, by universe and target, with and without
repeated settlement prints. Shaded: the pre-registered ±0.0044 bound.*

The negative result holds. In all three universes that have a FinBERT block, on both targets, and
in both versions of the stale-print treatment, the interval excludes an improvement of the
pre-registered size. In technology and biotechnology the test could have found such an effect —
its minimum detectable effect is 0.08 to 0.89 times the bound — and did not.

The figure also shows the study's main limitation. Precision and treatment are inverted. Where the
test is precise, FinBERT is a single feature built from eight sampled headlines per company-day
with no article body. Where the block is complete, in energy, the interval is an order of magnitude
wider, a sensitivity that flags the missing-news days does not confirm, and one cell clears the
bound by 0.00016. What is established with power is that **sampled headline tone** does not help.
That the full block does not help is consistent with the evidence, not demonstrated by it.

## Limitations

The corpus skews toward press releases and trade coverage, so tone is compressed, and source
breadth is narrow. I used one volatility definition and one model family. Test windows are small:
several folds carry fewer than thirty positive jump cases, so per-fold estimates are noisy by
construction. The claim is correspondingly narrow: **no effect found, with this design, on these
data**, not that sentiment is uninformative in general.

## What I would do differently

I measured the wrong variable. Current work has moved from tone to *change between documents over
time* — how a company shifts the metrics it emphasizes between reports, which is where recent
studies locate abnormal-return predictability. That framing also suits language models, which
preserve the contextual qualifiers entity extraction collapses. I measured tone, at daily
frequency, against magnitude: the least favourable cell of a large design space. Knowing which
cell I was in is what this experiment bought.
