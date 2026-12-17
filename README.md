# Credit card fraud detection: scored in money, split by time

![tests](https://github.com/SUBHAM09713/credit-card-fraud-detection/actions/workflows/tests.yml/badge.svg)

Fraud models are usually judged by accuracy or ROC-AUC on a random split. Both flatter the model.
With 0.17% fraud, "never flag anything" is 99.8% accurate, and a random split lets the model train on
transactions from after the ones it is tested on. This project trains on the past, tests on the
future, and asks the question a bank actually asks: **how many euros does the model save once
someone has to review every alert?**

## Data

284,807 European card transactions from two days in September 2013, with 492 frauds (0.173%).
They were published by the ULB Machine Learning Group (Dal Pozzolo et al., 2015) and are loaded
here from [OpenML #42175](https://www.openml.org/d/42175), which keeps the `Time` column.
Features `V1`–`V28` are anonymised PCA components. `Amount` is the transaction value, and I added
`hour` from `Time`.

**Split by time, not at random:**

| part | hours | transactions | frauds |
|---|---|---|---|
| train | 0 – 33.4 | 170,884 | 360 |
| validation | 33.4 – 40.3 | 56,961 | 57 |
| test | 40.3 – 48 | 56,962 | 75 |

Model selection and threshold choice use only the validation period. The test period is touched once.

## Models

| model | val PR-AUC | test PR-AUC | test ROC-AUC | recall at 90% precision |
|---|---|---|---|---|
| logistic regression | 0.645 | 0.692 | 0.975 | 0.44 |
| logistic regression, class-weighted | **0.776** | 0.753 | 0.984 | 0.68 |
| gradient boosting (HistGB) | 0.750 | **0.802** | 0.985 | 0.72 |
| gradient boosting, class-weighted | 0.760 | 0.756 | 0.965 | 0.65 |

![precision-recall curves](assets/precision_recall.png)

What this shows:

- **ROC-AUC barely separates them (0.965–0.985). PR-AUC does (0.69–0.80).** With so few positives,
  ROC-AUC is dominated by the huge pool of easy legitimate transactions.
- **Class weights helped logistic regression (+0.06) but hurt gradient boosting (−0.05).**
  "Always rebalance imbalanced data" is not a rule.
- **Validation picked a different model from the one that did best on test.** Class-weighted
  logistic regression won on validation, while plain gradient boosting won on test. A paired bootstrap
  (`src/bootstrap.py`, 2,000 resamples) shows why. On test, boosting wins 91% of resamples, but the
  95% interval for the gap is −0.009 to +0.119. On validation the order flips: boosting wins only
  7% of resamples. With 57 and 75 frauds, a few points of PR-AUC is within noise. I kept the
  validation choice for every result below rather than switching after seeing the test set.

## Turning scores into decisions

Cost = **euros of fraud that slip through** + **€5 for every alert** a person has to review.
The threshold is chosen on validation to minimise this cost, then applied to the test period.

![cost against alert volume](assets/cost_curve.png)

Results on the test period (class-weighted logistic regression, 75 frauds worth €7,729 in total):

| policy | alerts | frauds caught | false alarms | fraud € missed | total cost |
|---|---|---|---|---|---|
| no model, no alerts | 0 | 0 / 75 | 0 | €7,729 | €7,729 |
| default threshold 0.5 | 2,405 | 68 / 75 | 2,337 | €2,341 | **€14,366** |
| **cost-tuned threshold (from validation)** | **57** | **51 / 75** | **6** | €3,302 | **€3,587** |
| best possible threshold (picked on test, reference only) | 72 | 55 / 75 | 17 | €2,640 | €3,000 |

- **The default 0.5 threshold is worse than having no model at all.** Class weighting pushes
  probabilities up, so 0.5 raises 2,405 alerts. Reviewing them costs more than the fraud they stop.
- **The tuned threshold cuts the loss by 54%** (€7,729 → €3,587) with 57 alerts in about 8 hours,
  and 9 of every 10 alerts are real fraud. It gets within €587 of the best threshold possible in hindsight.
- Most frauds here are small (median €4.69), so catching every one is not worth €5 a review.
  The money is in the larger ones.

**When reviews cost more or less** (threshold re-chosen on validation each time):

| € per review | alerts | recall | precision | total cost |
|---|---|---|---|---|
| 1 | 360 | 85% | 18% | €2,727 |
| 5 | 57 | 68% | 89% | €3,587 |
| 20 | 57 | 68% | 89% | €4,442 |
| 50 | 53 | 67% | 94% | €5,987 |

With cheap reviews, it pays to cast a wide net. With expensive ones, only the near-certain cases are worth a look.

## Random split vs time split

I trained the same model on a random stratified 80/20 split, the usual tutorial setup. It scored
PR-AUC **0.704**, against **0.753** on the time split. In this dataset the random split did *not*
inflate the score. The data covers only two days, so there is little drift to hide, and the two
numbers come from different test sets of a few dozen frauds each. I still use the time split
because it is the only one that matches how the model would be used. I report the comparison
as measured rather than claim the usual result.

## Limitations

- Two days of data. Real fraud patterns shift over weeks, and this test cannot show that.
- The cost model is simple. It leaves out chargeback fees, customer friction from blocked cards,
  and the limited number of reviewers.
- PCA features cannot be interpreted, so there is no feature-level explanation of alerts.
- With 75 test frauds, every number above has wide error bars (see the bootstrap).

## Run it

```bash
pip install -r requirements.txt
python -m src.evaluate      # downloads the data from OpenML on first run, ~5 min on a laptop CPU
python -m src.bootstrap     # model-comparison uncertainty
pytest -q                   # 5 tests, including a small end-to-end run
```

Results land in `results/metrics.json` and `results/bootstrap.json`. Charts go in `assets/`.

```
src/data.py        loading, hour feature, time split
src/models.py      the four models
src/costs.py       money-based cost, cost curve, threshold choice
src/evaluate.py    full run: metrics, decisions, sensitivity, random-split comparison
src/bootstrap.py   paired bootstrap of the model gap
src/plots.py       charts
```
