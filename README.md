# Market Intelligence Copilot

**Does news sentiment improve volatility forecasting? A negative result.**

I tested whether news sentiment, measured with FinBERT, improves next-day volatility forecasts
beyond what price history already provides. **Headline tone does not, and the test had the power
to rule out an improvement worth caring about.** Sentiment built from full article text points
the same way, but it exists in only one of the universes, where the evidence is far less precise.

The result is negative on purpose. What the project demonstrates is the design: point-in-time
discipline, an ablation that isolates each feature block, temporal validation, and a deliberate
attempt to falsify my own conclusion — across **three** asset universes for the FinBERT block,
plus a fourth, financials, where only the news-volume block could be tested because its FinBERT
data does not exist. That includes a
[pre-registered robustness study](#robustness-removing-the-window-overlap) that rebuilt the test
on targets the original design had contaminated.

| Measure | Value |
|---|---|
| Overlap-free targets, pre-registered equivalence test on QLIKE | **negative confirmed in 3 of 3 universes, on both targets, in both stale-print versions** |
| Walk-forward ΔR² from the FinBERT block | **−0.0016**, positive in 3 of 6 folds |
| Permutation importance: five-day return volatility vs. strongest FinBERT feature | 0.5558 vs. 0.0014 (**408x**) |
| Persistence baseline R² on the original target | 0.8061 — but see below: four fifths of that target is already observed when the forecast is made |
| Best model including FinBERT | 0.7403 |
| Universes tested | energy, technology, biotechnology, financials |

📄 **Full writeup:** [docs/portfolio/article.md](docs/portfolio/article.md)

---

## The finding in two figures

![Persistence versus models](docs/portfolio/figures/02_persistence_vs_models.png)

Out-of-sample R² on next-day volatility of daily returns. A persistence baseline — tomorrow's volatility
equals today's — beats every model, including the one with sentiment. The level of that baseline is
inflated by window overlap; the comparison between the bars is not, and the robustness study below
redoes it on targets without the overlap.

![Walk-forward by fold](docs/portfolio/figures/04_walkforward_by_fold.png)

ΔR² from adding the FinBERT block, fold by fold. The sign alternates. That is what noise looks
like, and it is why a single favourable split is not evidence.

---

## Pipeline

![Pipeline architecture](docs/portfolio/figures/01_architecture.png)

End to end, with the data volume at each stage. The blue badges mark where point-in-time
discipline is enforced: no forward-fill across trading calendars, features built at day *t* with
the target at *t+1*, and temporal validation rather than random cross-validation.

---

## What is in this repository

| Path | Contents |
|---|---|
| `src/ingestion` | Data acquisition from EIA, FRED and EODHD. Resumable pulls, raw payloads kept immutable. |
| `src/cleaning` | Point-in-time cleaning. No forward-fill, log returns on the native series, non-positive prices preserved, outliers flagged rather than dropped. |
| `src/sentiment` | FinBERT scoring of 45,834 unique articles (title and body) and daily aggregation to asset-days. |
| `src/model` | Feature matrix, the M0–M3 ablation, and the walk-forward evaluation. |
| `src/sectors` | The same experiment generalized to three equity universes. |
| `src/validation` | Point-in-time checks. |
| `notebooks/01`–`04` | Data exploration, corpus, sentiment, and the volatility study. |
| `docs/portfolio/article.md` | The writeup. |
| `docs/portfolio/figures/` | Figures, 300 dpi PNG and SVG, plus 1080×1080 versions. |
| `docs/portfolio/data/` | The metric CSVs behind every figure. |
| `docs/portfolio/scripts/` | Scripts that regenerate the metrics and verify every published claim. |

---

## Reproducing the numbers

No figure hardcodes a value. Every one reads from `docs/portfolio/data/*.csv`, which is
regenerated from the parquet datasets by a single script, which in turn imports `src/` without
modifying it.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt

python docs/portfolio/scripts/compute_metrics.py all     # metrics  -> docs/portfolio/data/
python docs/portfolio/figures/scripts/make_figures.py    # figures  -> docs/portfolio/figures/
python docs/portfolio/scripts/verify.py                  # checks every published claim
```

`verify.py` cross-checks each numeric claim in the writeup against the CSV it came from, enforces
the length limits, and scans for over-claiming — for example, it fails if the text says the model
works, or attributes the FinBERT result to four sectors when the block was isolated in three.

### Running the experiments directly

```bash
python -m src.model.train         # level target: ablation + walk-forward
python -m src.model.train_jumps   # jump target: classification + walk-forward
python -m src.sectors.ablation    # multi-sector generalization
```

---

## Data is not versioned

`data/` is excluded from the repository. The news corpus alone is 194 MB, past GitHub's file
limit, and the raw payloads are redownloadable from their sources. To rebuild it you need API
credentials in a `.env` file — copy `.env.example` and fill in your own keys:

```
EIA_API_KEY=...
FRED_API_KEY=...
EODHD_API_TOKEN=...
```

The EODHD news endpoints require a paid plan. The financials basket in the generalization test was
never downloaded for that reason, which the writeup states explicitly rather than working around.

---

## Robustness: removing the window overlap

The original target has an artefact. Next-day volatility is a five-day rolling standard deviation,
and so is the feature it is predicted from: they share four of their five days. The persistence
R² of **0.8061 is therefore largely window accounting**, not forecasting skill — four fifths of the
quantity being predicted is already observed when the prediction is made. The number is correct
for the target as defined, and a poor description of what the baseline can do.

That matters for the conclusion, not just for the wording: a baseline inflated by overlap leaves a
small residual, and a small residual is where a real but modest signal would hide.

So the test was rebuilt on two targets with **no overlap** — next-day squared return, and the sum
of squared returns over the next five days — in variance units, scored with **QLIKE**, against a
**log-HAR** baseline that is positive by construction. Decision rule: an equivalence test against a
bound of **0.0044** QLIKE, the loss of a forecast carrying a constant 10% proportional error in
variance. Everything was pre-registered and committed before a single model ran.

![Robustness forest plot](docs/portfolio/figures/06_robustness_forest.png)

90% intervals for the QLIKE gain from adding FinBERT, by universe and target, with and without
repeated settlement prints. Shaded: the pre-registered ±0.0044 bound.

**The negative result holds** in all three universes with a FinBERT block, on both targets, in both
stale-print versions. In technology and biotechnology the test had the power to find an effect of
the pre-registered size — minimum detectable effect 0.08 to 0.89 times the bound — and did not.

**The main limitation is visible in the figure: precision and treatment are inverted.** Where the
test is precise, FinBERT is one feature built from eight sampled headlines per company-day with no
article body. Where the block is complete, in energy, the interval is an order of magnitude wider,
a sensitivity for missing-news days does not confirm, and one cell clears the bound by 0.00016. So
what is established with power is that *sampled headline tone* does not help; that the full block
does not help is consistent with the evidence rather than demonstrated by it.

| | |
|---|---|
| Pre-registration | [docs/robustness/PREREGISTRO.md](docs/robustness/PREREGISTRO.md) (with Amendment 1 and its disclosure) |
| Phase 1 results | [docs/robustness/RESULTADOS_FASE1.md](docs/robustness/RESULTADOS_FASE1.md) |
| Phase 2, Model Confidence Set | [docs/robustness/RESULTADOS_FASE2_MCS.md](docs/robustness/RESULTADOS_FASE2_MCS.md) |
| Code | `src/robustness/` — `python -m src.robustness.run_phase1`, `.mcs`, `.ceiling` |

Two by-products worth stating because they do not flatter the original work. A GARCH(1,1) is in the
90% model confidence set in 21 of 24 cells and has the lowest QLIKE in most of them, beating the
whole HAR family and the published model. And the published model, retrained on variance targets,
produces 948 non-positive variance forecasts, which disqualifies it from any QLIKE-based decision.

---

## Scope of the claim

No effect was found, with this design, on these data. That is not the same as "sentiment is
uninformative".

The corpus skews toward press releases and trade coverage, so tone is compressed. Source breadth
is narrow. I used one volatility definition and one model family. Several walk-forward folds carry
fewer than thirty positive cases, so per-fold estimates are noisy by construction. The FinBERT
block itself was isolated in three universes, not four.

The writeup lists these limitations before a reader has to find them, and says what I would do
differently: the current work in this area measures *change between documents over time* rather
than tone, which is a different variable than the one I tested.

---

## Stack

Python 3.12 · pandas · scikit-learn (`HistGradientBoosting`) · PyTorch + Transformers
(FinBERT, `ProsusAI/finbert`) · pyarrow · matplotlib
