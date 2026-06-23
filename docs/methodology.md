# Methodology notes

Supplementary detail behind the choices in `analysis/priority_scoring_analysis.py`. The README has the high-level walkthrough; this file is the deeper "why".

---

## Why a hand-built Priority Score on top of ML?

A purely model-driven ranking would have been easier to produce but harder to defend at the client handover. The client needed to be able to answer the question *"why is this school higher than that one?"* without saying *"because the model says so"*.

A transparent scoring formula gives the client:

- **An explanation.** Every score is a sum of three readable terms.
- **A control.** If the client wants to weight Indigenous % more heavily in a future round, they change a single number.
- **An audit trail.** Every line item in the Top 200 has a Priority Score that the client can decompose.

The K-Means segmentation and Random Forest classifier sit *around* the priority score, not in place of it.

---

## Why K-Means, and why k=4?

K-Means was chosen over hierarchical clustering or DBSCAN because:

- The dataset has ~10,000 rows — well inside K-Means' efficient operating range.
- The features are all continuous numerics on broadly comparable distributions after `StandardScaler`.
- The client needed a small, fixed number of segments. K-Means lets you specify that directly.

The Elbow Method was run for `k ∈ [2, 8]`. The inertia curve had a clear bend around k=4. Beyond k=4 the additional segments fragmented the market into groups too small for the client's sales pipeline to act on differently.

**Trade-off:** k=4 is partly a product decision, not just a statistical one. A purely statistical reading of the elbow might also support k=3. I chose 4 because the resulting segments matched a meaningful business taxonomy (high priority / strong opportunity / mainstream / lower priority) that the client could brief their sales process around.

---

## Why Random Forest specifically?

The classifier had two jobs:

1. **Validate the priority logic.** If a tree-based model can recover the high-priority pattern from features that *don't* include the target signal, the pattern is real and the priority scoring is defensible.
2. **Be reusable on new data.** When the client adds new schools to the system later, the trained model can score them automatically without re-running the full pipeline.

Random Forest specifically because:

- It handles a mix of continuous and categorical features cleanly.
- `class_weight='balanced'` deals with the natural class imbalance (high-priority schools are a minority of the national list).
- Feature importances drop out of the trained model directly, which gave a useful sanity check (ICSEA and LBOTE_pct ranking highest aligned with intuition).
- It's a known, well-trusted model for a small-business stakeholder. Easier to explain than gradient boosting.

A logistic regression baseline was considered. Random Forest was preferred because the feature interactions matter here — for example, the joint effect of low ICSEA *and* high LBOTE on priority is non-linear, and trees capture that without manual feature crosses.

---

## Data leakage — the most important design choice in this pipeline

The target variable, `High_Priority`, is derived directly from `Indigenous_pct` (1 if Indigenous_pct ≥ 10%, else 0).

If `Indigenous_pct` were included as a model feature, the model would achieve a near-perfect AUC by trivially looking up the target. That score would be meaningless: it would prove nothing about whether the priority pattern is visible elsewhere in the data.

I excluded `Indigenous_pct` from the feature set. The model then had to learn the pattern from `ICSEA`, `Enrolments`, `LBOTE_pct`, `Teaching Staff`, `Full Time Equivalent Teaching Staff`, and `Bottom SEA Quarter (%)` alone.

The held-out AUC of **0.972** on the real dataset says the priority pattern is genuinely embedded in the broader school profile. That's the result that made the priority scoring defensible at handover.

If a future iteration wants to use `Indigenous_pct` as a feature, the target needs to be re-defined to come from somewhere genuinely independent (for example, actual CRM conversion outcomes once those exist).

---

## Discrepancy in row counts (3,344 vs 3,278)

In the original client engagement, **3,344** schools met the `Indigenous_pct ≥ 10%` threshold but only **3,278** were used in the final ML pipeline. The 66-row gap is schools with incomplete ICSEA or staff fields that were dropped during the `.dropna()` step before classification.

This is intentional and was documented in the project report. The two numbers serve different purposes:

- **3,344** is the addressable market size — the answer to *"how many schools are high priority?"*
- **3,278** is the modelled population — the answer to *"how many rows did the classifier actually train and validate on?"*

Both numbers are correct in the contexts they appear.

---

## Ethical framing

Indigenous enrolment data is used in this pipeline as an indicator of **product relevance and community benefit** — never as a deficit label or a proxy for disadvantage.

The product the client sells is a cultural education resource. A higher Indigenous enrolment makes the product more directly relevant to the school community it serves. That is the lens the score reflects.

This framing was reinforced consistently — in the written report, the dashboard headings, the client-facing presentation, and the priority score commentary throughout the code.
