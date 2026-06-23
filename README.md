<div align="center">

# Australian Schools Priority Targeting Model

### Data-driven priority scoring, K-Means segmentation, and Random Forest validation for a national schools outreach pipeline.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)](https://powerbi.microsoft.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

</div>

---

## TL;DR

This was the data-analytics workstream of a postgraduate capstone delivered to a real Australian small-business client. The client had a list of nearly **10,000 schools** and was approaching them one-by-one with no targeting logic. The pipeline in this repo cleans the raw data, builds a custom **priority score**, segments the market with **K-Means** (k=4), validates the priority logic with a **Random Forest classifier** (AUC **0.972** on the real dataset), and exports a **Top 200** ranked outreach list ready for CRM import.

> ⚠️ **About the data:** The real client dataset is private and is **not** included in this repository. A small **synthetic sample** (`sample_data/sample_schools_synthetic.csv`) is provided so the pipeline is fully runnable as a demonstration.

---

## The business problem

A small Australian business sells a cultural-education product into the schools market. The total addressable list is nearly 10,000 schools across all eight states and territories. The client was manually emailing schools with no segmentation, no scoring, and no way to measure the relative fit of one school versus another.

The asks were:

1. Identify which schools were the **strongest fit** for the product (and defend that ranking with evidence).
2. Group the national market into a **small number of segments** the client could actually act on.
3. Produce an operational **Top 200 list** ready for direct import into the team's CRM.

---

## The approach

```
   Raw schools data  ─►  Cleaning  ─►  Feature engineering  ─►  Priority Score
                                                                      │
                                                                      ▼
        Top 200 CRM list  ◄──  Validated ranking  ◄──  K-Means segmentation (k=4)
                                       ▲
                                       │
                          Random Forest classifier  (AUC 0.972)
```

Three layers, deliberately stacked:

- **Priority Score** is a transparent, hand-engineered formula. The client can read it, understand it, and challenge it. This is the operational ranking.
- **K-Means** finds the natural market structure. It is unsupervised, so it doesn't see the priority score — and the segments it produces still line up cleanly with that scoring, which is a useful independent check.
- **Random Forest** validates the priority logic. If a model can recover the high-priority pattern from features that *don't* include the target signal, the pattern is real.

---

## Key results (from the real engagement)

| Metric | Value |
|---|---|
| Total schools in the master dataset | 9,855 |
| Schools meeting the high-priority threshold | 3,344 |
| Schools in the final ML pipeline (after row-level data completeness filter) | 3,278 |
| Random Forest AUC (held-out test set) | **0.972** |
| Market segments produced by K-Means | 4 |
| Operational outreach list delivered | Top 200 (national) + Top 200 (state-level Phase 1) |

> The numeric results above are from the real client engagement, not the synthetic demo data. The demo run produces qualitatively similar shape but smaller, noisier numbers because it works on 100 randomly generated rows.

---

## Methodology

### 1 · Data cleaning

The raw input was eight separate state/territory school files merged into one master dataset (≈10,000 rows, 30+ columns). Cleaning focused on the columns the downstream model actually depended on:

- **Indigenous Enrolments (%)** — missing values treated as 0 (in the source, blanks here typically mean "very small or zero")
- **ICSEA** — median imputation (a defensible default for a roughly normally-distributed socio-educational index)
- **Total Enrolments** — median imputation
- **Email** — flagged as a binary `Has_Email` because downstream outreach needs a contact channel

### 2 · The Priority Score (transparent, hand-engineered)

```python
Priority_Score = (Indigenous_pct × 2)
               + ((1200 − ICSEA) × 0.05)
               + (Enrolments × 0.01)
```

Why those weights:

- **Indigenous % × 2** — product relevance is the single most important signal. A small change here should move the score noticeably.
- **(1200 − ICSEA) × 0.05** — ICSEA ranges roughly 700–1200, so the gap-to-1200 sits in a 0–500 band. Multiplying by 0.05 keeps its contribution comparable to the Indigenous % term without overwhelming it.
- **Enrolments × 0.01** — acts as a tie-breaker. Bigger schools edge out similar smaller ones without dominating the score.

Framing note: Indigenous enrolment data is used here as an **indicator of product relevance and community benefit**, never as a deficit label. This framing was a deliberate decision throughout the project.

### 3 · K-Means segmentation (k = 4)

Features used: `Indigenous_pct`, `ICSEA`, `Enrolments`, `LBOTE_pct`, all standardised with `StandardScaler`. The Elbow Method showed diminishing returns past k=4, and four segments was the natural break point that was also small enough for a non-technical client to act on:

1. **High Priority** — high Indigenous %, often remote
2. **Strong Opportunity** — moderate Indigenous %, regional
3. **Mainstream Urban** — low Indigenous %, major cities
4. **Lower Priority** — very low Indigenous %, high ICSEA, urban

### 4 · Random Forest validation — and avoiding data leakage

This is the part I'd most want a reviewer to look at.

The classifier's job was to predict the `High_Priority` flag (`Indigenous_pct ≥ 10%`). The temptation is to throw every available feature at it — including `Indigenous_pct`. That would produce a near-perfect AUC and prove absolutely nothing, because the target is *derived from* `Indigenous_pct`. The model would just be looking up the answer.

I deliberately **excluded** `Indigenous_pct` from the model inputs. The features used were: `ICSEA`, `Enrolments`, `LBOTE_pct`, `Teaching Staff`, `Full Time Equivalent Teaching Staff`, `Bottom SEA Quarter (%)`.

The model still hit **AUC 0.972** on the held-out test set. That tells me the priority pattern is genuinely visible in the rest of the school profile — not just being looked up from the target column. That's what made the priority scoring defensible at the client handover.

---

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Data | `pandas`, `numpy`, Excel (raw inputs) |
| Modelling | `scikit-learn` — `KMeans`, `RandomForestClassifier`, `StandardScaler`, `train_test_split`, `roc_auc_score` |
| Visualisation | `matplotlib`, `seaborn`, Power BI (client-facing dashboard) |
| Notebook environment | Jupyter |

The accompanying Power BI dashboard (built on the cleaned dataset this pipeline produces) is **not** included in this repo because `.pbix` files embed the source data.

---

## Repository structure

```
schools-priority-segmentation-capstone/
├── README.md                              ← you are here
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── analysis/
│   └── priority_scoring_analysis.py       ← end-to-end pipeline
│
├── sample_data/
│   ├── generate_sample_data.py            ← synthetic data generator
│   └── sample_schools_synthetic.csv       ← 100 fake rows, runnable demo
│
└── docs/
    └── methodology.md                     ← deeper methodology notes
```

---

## How to run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/schools-priority-segmentation-capstone.git
cd schools-priority-segmentation-capstone

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the pipeline on the synthetic sample
cd analysis
python priority_scoring_analysis.py
```

The script will print summary statistics to the terminal, save the chart images alongside the script, and export `Top200_Priority_Schools_DEMO.csv` and `Cleaned_Schools_Data_DEMO.csv`.

To regenerate the synthetic sample (with a different random seed, for example):

```bash
cd sample_data
python generate_sample_data.py
```

---

## Limitations and reflections

A few things I would do differently with more time, and which would be the natural next-step improvements:

- **No behavioural signal yet.** The current Priority Score uses static school attributes only. Once the CRM accumulates outreach engagement data (opens, replies, conversions), the model should be retrained with those as features. That moves it from a static ranking to a learning system.
- **Weights are defensible, not optimised.** The Priority Score weights (2, 0.05, 0.01) were chosen for interpretability and proportionate contribution, not tuned against an outcome. Once conversion data exists, the weights become learnable rather than chosen.
- **k=4 is a product decision as much as a statistical one.** The elbow method supported a small k, but the choice of 4 over 3 or 5 was also driven by what was operationally useful for the client. Worth flagging explicitly.
- **The classifier is a validator, not a predictor of revenue.** A high AUC here means the priority pattern is recoverable from school features — it does not mean those schools will convert. Conversion modelling is the next problem.

---

## About this work

This pipeline was the data-analytics workstream of a six-person Master of Business Information Systems capstone at the **Australian Institute of Higher Education** (Melbourne). I led both the team and this objective. The deliverables included this analysis pipeline, a Power BI executive dashboard, a CRM-ready Top 200 outreach list, and a written report with methodology, limitations and recommendations.

The other two workstreams in the project — stakeholder research and a custom CRM build — are not in scope of this repository.

📧 [ahmed.rafsan108@gmail.com](mailto:ahmed.rafsan108@gmail.com) · 🔗 [LinkedIn](https://www.linkedin.com/in/ahmed-al-rafsan-/) · 📍 Melbourne, Australia
