# Fraud Detection — IEEE-CIS

A fraud-detection project on the **IEEE-CIS Fraud Detection** dataset, built as one continuous
path from the business question to production serving. Not a pile of notebooks: **11 steps
(0–10), each with a documented reason** for why it is done the way it is.

The dataset is an unforgiving case: heavily imbalanced (3.5 % fraud), strongly anonymized (most
features are called `C1`, `D15`, `V280`) and **unstable over time**. That is exactly what makes
it a useful exercise — it does not forgive carelessness.

---

## Result in one sentence

A **LightGBM** model with **PR-AUC ≈ 0.47** on the test set (baseline 0.067), an
**amount-dependent cost threshold**, **SHAP explanations** for individual cases, and a
**FastAPI scoring endpoint** with **PSI drift monitoring**.

---

## Dataset

| Property | Value |
|---|---|
| Transactions | 590,540 × 394 columns |
| Fraud | 20,663 (3.499 %) — 1 fraud per 27 legitimate |
| Time span | 182 days (~6 months), `TransactionDT` offset |
| Fraud rate over time | 2.569 % → 4.123 % (not constant) |
| Identity data available | 144,233 rows (24.4 %) |
| Columns >50 % missing | 174 |
| Integrity | `TransactionID` unique, no duplicate rows |

Two facts from this table drive every later decision: the **class imbalance** (accuracy is
worthless, so PR-AUC and a cost matrix are required) and the **drifting fraud rate** (a random
split would leak the future, so the split must be time-based).

---

## Repository structure

```
.
├── notebooks/              # 10 notebooks (01–10), all executed for real
├── pdf/                    # one PDF per notebook, with per-cell explanation boxes
├── charts/                 # result charts used in this README
├── src/
│   ├── metrics.py               # pr_auc, lift_at, kosten_pauschal (cost function)
│   ├── psi.py                   # PSI drift (numeric + categorical)
│   ├── make_charts_tex.py       # charts/ as real LaTeX/TikZ figures (Helvetica)
│   ├── make_pdf.py              # notebook -> HTML/PDF with per-cell explanation boxes
│   ├── serving/
│   │   ├── app.py               # FastAPI: /health, /predict, /predict_batch
│   │   ├── model.txt            # trained LightGBM model
│   │   └── feature_config.json  # feature order, category codes, threshold
│   └── _make_nb0*.py            # reproducible notebook generators
├── dbt_fraud/              # dbt pipeline (DuckDB): staging → intermediate → mart
└── requirements.txt
```

### The dbt pipeline

Feature engineering lives in a **dbt project on DuckDB**, not hidden in a notebook. Features
created inside a notebook are neither reproducible nor testable.

```
staging/       stg_transactions, stg_identity         (raw data, 1:1)
intermediate/  int_card_features, int_time_features   (aggregates, past-only)
marts/         fct_fraud_features                     (final feature table)
```

Two decisions that make the difference:

1. **Frequency features are strictly past-based.** A counter such as "how often has this card
   appeared so far" may only count rows *before* the current one. Otherwise the model knows the
   future — leakage — and the test metric becomes an illusion.
2. **A 7-day gap** between training and validation periods. Aggregates would otherwise bleed
   across the split boundary.

---

## Method — the eleven steps (0–10)

| # | Step | Notebook | Core statement |
|---|---|---|---|
| 0 | Frame the decision | — (Notion) | Fraud is a **decision problem**, not a model problem: fix metric, threshold and capacity *before* modelling |
| 1 | Data quality | `01_datenqualitaet.ipynb` | The fraud rate drifts over time — a data problem, not a model problem |
| 2 | Split & cleaning | `02_split_und_bereinigung.ipynb` | Time-based 70/15/15 split with a 7-day gap; do **not** impute missing values |
| 3 | Metric framework | `03_metrikgeruest.ipynb` | At 3.5 % fraud, accuracy is worthless — PR-AUC and lift are what count |
| 4 | Baseline | `04_baseline.ipynb` | Logistic regression as a yardstick, not as an alibi |
| 5 | Imbalance | `05_imbalance.ipynb` | `scale_pos_weight` vs. resampling — what actually helps? |
| 6 | Model build-out | `06_lightgbm.ipynb` | LightGBM: PR-AUC ≈ 0.41 → a model with substance |
| 7 | Threshold via cost matrix | `07_kostenmatrix.ipynb` | The threshold is a **business decision**, not a model decision |
| 8 | Significance | `08_signifikanz.ipynb` | Walk-forward CV + bootstrap: is the difference real? |
| 9 | Explainability (SHAP) | `09_shap.ipynb` | Global + local — and the honest limit at anonymized features |
| 10 | Operations & monitoring | `10_betrieb.ipynb` | Model artifact, FastAPI endpoint, PSI drift check |

---

# Results

Every number below comes from a real execution of the notebooks. Charts are in `charts/`.

## 0. Frame the decision first

Before any model exists, the business side is fixed: *what is more expensive — a missed fraud
or a false alarm? Who decides when an alert fires? How much review capacity is there?* Those
answers set the metric, the threshold and the model choice — not the other way round. Without a
baseline, no model number means anything. Steps 3, 5 and 7 all trace back to this step.

## 1. The model chain — where the jump came from

![Model chain](charts/01_modellkette_prauc.png)

PR-AUC baseline equals the fraud rate, **0.033** — not 0.5. The chain:

| Model | PR-AUC | vs. baseline |
|---|---|---|
| Random (fraud rate) | 0.0330 | 1.0× |
| Logistic regression, unweighted | 0.0545 | 1.7× |
| Logistic regression, class weights | 0.0673 | 2.0× |
| All 7 imbalance strategies (best: SMOTE 100 %) | 0.1043 | 3.2× |
| **LightGBM** | **0.4110** | **12.5×** |
| LightGBM (test set, opened once) | 0.4680 | 14.2× |

**The reading:** going from logistic regression to LightGBM added **+0.307 PR-AUC**. All seven
imbalance strategies together added only **+0.071**. The dominant lever is the **model family**,
not the imbalance treatment and not the tuning.

![What worked](charts/02_hebel_vergleich.png)

The waterfall makes it explicit: imbalance +0.0713, model family +0.3067, and the tuning step
actually **cost** −0.0097 (the lightly tuned variant scored 0.4013, below the default 0.4110).
Tuning is not free progress.

## 2. Why accuracy is the wrong metric

At a 3.3 % fraud rate, a model that always predicts "no fraud" gets **96.7 % accuracy** and
catches nothing. The metric framework (step 3) shows this directly:

| Model | Accuracy | PR-AUC | MCC | Recall |
|---|---|---|---|---|
| A — always "no fraud" | 0.9670 | 0.0330 | 0.0000 | 0.000 |
| B — random | 0.4976 | 0.0329 | −0.0016 | 0.498 |
| C — weakly informative | 0.9216 | 0.2632 | 0.2681 | 0.460 |

Model A has the *highest* accuracy and finds *nothing*; MCC (0.00) exposes it mercilessly.
That is why this project reports **PR-AUC, lift, MCC and cost** throughout.

## 3. Baseline and imbalance — honest but weak

The logistic regression baseline confirms the metric framework: unweighted it reaches PR-AUC
0.0545 with a recall of **0.007** (it finds almost nothing); with class weights, 0.0673 at
recall 0.641. Lift in the top 5 % is only 2.63×.

Step 5 tests **seven imbalance strategies** on an identical LogReg:

| Strategy | PR-AUC | Cost (val, €) |
|---|---|---|
| SMOTE (100 %) | 0.1043 | 214,560 |
| SMOTE (50 %) | 0.1004 | 214,600 |
| Class weights | 0.0948 | 215,610 |
| No treatment | 0.0735 | 214,860 |

The PR-AUC spread looks large (0.0735 → 0.1043), but the **cost spread is tiny** (214,560 € vs.
215,610 €, ~0.5 %). At this threshold all strategies land in the same place — a first hint that
the *threshold* matters more than the *imbalance trick*.

## 4. LightGBM — the actual jump

| Variant | PR-AUC |
|---|---|
| LightGBM default, 200 rounds | 0.4110 |
| LightGBM with early stopping | 0.4085 |
| LightGBM lightly tuned | 0.4013 |
| Logistic regression (reference) | 0.1122 |

3.7× the LogReg reference (+0.2987). Native categorical handling and missing-value handling
(no imputation) do the work that LogReg cannot. Gain-based importance:

```
R_emaildomain 12.36%  C1 11.24%  P_emaildomain 6.67%  C13 6.65%  D2 6.46%
log_amount 5.43%  card1_count 4.21%  addr1_count 4.20%  C14 4.05%  D15 4.04%
```

Lift at the top of the ranking is where the value sits: **26.6× in the top 0.5 %** (87.6 % of
those cases are fraud), 9.8× in the top 5 %.

## 5. The threshold is a business decision

Cost assumptions (step 7): **35 € per manual review, 110 € per chargeback**.

![Calibration](charts/08_kalibrierung.png)

**First, calibrate.** The raw LightGBM score averages 0.2274 on validation while the true fraud
rate is 0.0330 — the score is **6.9× too high**. Any cost rule built on raw scores would be
wrong. After isotonic calibration the mean is 0.0332, essentially exact. (PR-AUC barely moves:
0.4110 → 0.4035 — isotonic is monotone, it only creates ties.)

![Cost comparison](charts/03_kosten_vergleich.png)

| Decision rule | Cost (€) | % of baseline | Reviewed | Missed | Recall |
|---|---|---|---|---|---|
| No model (let everything through) | 488,271 | 100.00 % | 0 | 1,870 | 0.000 |
| Global threshold, raw scores | 353,137 | 72.32 % | 3,008 | 920 | 0.508 |
| Global, calibrated | 355,749 | 72.86 % | 2,900 | 944 | 0.495 |
| **Amount-dependent (recommended)** | **332,584** | **68.11 %** | 3,017 | 1,005 | 0.463 |

"No model" is 488,271 € = 282,571 € in fraud amounts + 205,700 € in chargebacks.

![Amount threshold](charts/04_betragsschwelle.png)

The recommended rule is a **curve, not a number**:

```
p ≥ 35 / (amount + 110)
```

A 2 € transaction needs p ≥ 0.312 before a review is worth it; a 4,000 € transaction only needs
p ≥ 0.009. Why it works: the amount-dependent rule **reallocates review capacity** from cheap
transactions (18.2 % of reviews below 50 €, vs. 33.1 % for the global rule) to expensive ones
(24.3 % above 500 €, vs. 6.8 %). It drops 815 cases the global rule would have reviewed — only
121 of them actual fraud, worth 6,742 €, against 28,525 € in saved review costs.

Net effect: **332,584 € — 31.9 % below "no model" and 6.5 % below the best global threshold.**

## 6. Is the difference real?

![Walk-forward folds](charts/05_walkforward_folds.png)

Walk-forward cross-validation, 5 folds, 7-day buffer:

| Fold | PR-AUC LogReg | PR-AUC LightGBM | Difference |
|---|---|---|---|
| 1 | 0.0920 | 0.3487 | +0.2567 |
| 2 | 0.1311 | 0.4727 | +0.3415 |
| 3 | 0.1325 | 0.5026 | +0.3701 |
| 4 | 0.1223 | 0.4470 | +0.3247 |
| 5 | 0.2040 | 0.5422 | +0.3382 |

LightGBM wins **5 of 5 folds**; mean difference **+0.3262**; paired t-test **p = 0.0001**;
Cohen's d = **7.72** (very large).

Two honest caveats: the Wilcoxon test cannot go below p = 0.0625 at n = 5 — that is a property
of the test, not evidence against the effect. And the more robust evidence is the bootstrap on
the **test set** (57,175 rows, 400 paired resamples):

```
LogReg    PR-AUC 0.1390   95% CI [0.1278, 0.1502]
LightGBM  PR-AUC 0.4680   95% CI [0.4447, 0.4936]
Difference                +0.3289   95% CI [+0.3074, +0.3507]
Share of resamples with difference > 0: 100.0 %
```

The test set was opened **exactly once**, after all model selection was finished.

## 7. Explainability — and its honest limit

![SHAP groups](charts/06_shap_gruppen.png)

SHAP on 12,000 test cases. Top mean |SHAP|: `M4`, `C1`, `log_amount`, `P_emaildomain`,
`card1_count`, `R_emaildomain`, `card6`, `D2`, `C14`, `card1_addr_span`. Grouped:

| Group | Share of total |SHAP| |
|---|---|
| Device / card | 25.4 % |
| Distance / D-fields | 16.6 % |
| Counters (past) | 14.6 % |
| Product / e-mail | 14.2 % |
| Amount | 6.9 % |
| Missing values | 3.1 % |
| Time | 1.7 % |

The model leans on **device, card and past-count** signals, not on the amount — which is
reassuring for a fraud model.

Three local cases show what an explanation actually looks like:

- **A — hit (fraud, flagged):** 2,680 €, score 0.9465. Driven by `C1 = 5` (+1.135), `M4 = M0`
  (+0.618), `C14 = 1` (+0.601), `log(amount) = 7.89` (+0.478).
- **B — false alarm (legitimate, flagged):** 15.25 €, score 0.9945.
- **C — miss (fraud, not flagged):** 3,133.06 €, score 0.3821.

**Where explainability ends:** `C1`, `C13`, `C14`, `D2`, `D15` are **anonymized counting
features**. SHAP puts them at the top — and that is precisely the boundary. A SHAP plot can say
*"the model used this feature heavily"*; it cannot say *"this feature means X in the business."*
Comparing SHAP with gain importance, the top-8 lists agree on **6 of 8** features.

## 8. Operations and monitoring

![PSI drift](charts/07_psi_drift.png)

**Artifact.** `model.txt` **plus** `feature_config.json`. The config is not decoration: without
it the server does not know the feature *order* or the category codes. A model without its
config is unusable.

**Endpoint.** FastAPI with `/health`, `/predict`, `/predict_batch`. The quiet killer in
production: the server computes `log_amount` itself (`LN(1 + TransactionAmt)`), exactly as the
dbt pipeline does. If serving computes it differently from training, nothing crashes — the
scores are simply wrong. The notebook therefore checks **server score against notebook score**
on the same rows: identical.

**PSI drift, training → test:**

| PSI | Meaning | Action |
|---|---|---|
| < 0.10 | stable | none |
| 0.10 – 0.25 | moderate shift | watch |
| ≥ 0.25 | clearly shifted | check / retrain |

Finding: **3 features clearly shifted** (`addr1_count` 3.85, `addr1_card_span` 2.47,
`card1_count` 0.67), 4 to watch, the rest stable. The drift sits in the **counter features**,
not in the amount.

⚠️ **PSI is an early-warning system, not a verdict.** It measures a shift in the *input
distribution*, not in *quality*. That is why the notebook reports the actual PR-AUC per time
block next to it:

```
Block      n          Fraud rate   PR-AUC  Lift top 5%
Training   438,125    3.507 %      0.5967  12.73
Val         56,669    3.300 %      0.4234   9.93
Test        57,175    3.753 %      0.4680  10.75
```

PR-AUC training → test: 0.5967 → 0.4680. The model holds up, but the drop is a signal that this
model needs **retraining** in operation.

**What the minimal version is not:** no load balancer, no auth, no model registry, no rollback,
no shadow mode. The path is designed — not "finished".

---

## Reproduce

The dataset is **not** in the repo (~1.4 GB). Get it from
[Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data) and unpack into `data/`:

```
data/train_transaction.csv
data/train_identity.csv
data/test_transaction.csv
data/test_identity.csv
```

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) build the dbt pipeline (creates fraud.duckdb)
cd dbt_fraud
dbt run --profiles-dir .        # derive profiles.yml from profiles.yml.example
cd ..

# 2) run the notebooks in order (01 -> 10)
```

**Memory note:** the environment here has a 1 GB limit. The large table is therefore **never**
loaded into pandas as a whole — everything goes through DuckDB aggregation and `fetchnumpy()`.
With more RAM the steps can be simplified; the substantive decisions stay the same.

---

## What this project deliberately keeps honest

- **The fraud rate drifts** (step 1) — and it is not smoothed away.
- **The test set was opened exactly once** (step 8). No model selection afterwards.
- **`C1`, `C13`, `C14`, `D2`, `D15` are anonymized counting features.** SHAP puts them at the
  top — and that is where explainability ends. That is stated, not hidden.
- **The threshold is a cost decision**, not a model decision (step 7).
- **Monitoring finds drift; it does not fix it.** An alarm triggers work.

---

## License / context

Private learning and portfolio project. The IEEE-CIS dataset is subject to Kaggle's terms of use.
