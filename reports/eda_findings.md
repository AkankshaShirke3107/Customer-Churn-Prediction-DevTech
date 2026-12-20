# Exploratory Data Analysis (EDA) Findings — Telco Customer Churn

All figures and numbers below were computed directly from `data/processed/telco_churn_clean.csv` (`7,043` rows) by executing [churn_analysis.ipynb](../notebooks/churn_analysis.ipynb) and recorded in [eda_summary.json](eda_summary.json).

> **Methodological Caution (Correlation ≠ Causation):** All findings describe **observed statistical associations** in historical sample data. They do **not** prove causal effects. Unobserved factors (service quality, local competition, promotions, household income, or customer self-selection into contract tiers) may explain part of these patterns.

---

## Visualizations Generated (`reports/figures/`)

1. **`01_churn_distribution.png`** — Count and share of Retained vs. Churned customers (class imbalance check).
2. **`02_tenure_analysis.png`** — Tenure histogram by churn status and churn rate across 6 tenure bands.
3. **`03_charges_analysis.png`** — `MonthlyCharges` and `TotalCharges` density distributions plus churn rate by monthly charge band.
4. **`04_contract_payment_internet.png`** — Side-by-side churn rates and customer counts for `Contract`, `PaymentMethod`, and `InternetService`.
5. **`05_addon_services_churn.png`** — Comparison of all 6 internet add-on services and `PaperlessBilling`.
6. **`06_demographics_churn.png`** — Churn rates across `SeniorCitizen`, `Partner`, `Dependents`, and `gender`.
7. **`07_segment_heatmaps.png`** — Two interaction heatmaps: `Contract × tenure_band` and `InternetService × TechSupport` (with `%` and `n`).
8. **`08_correlation_and_engineered.png`** — Numeric correlation matrix and churn rate by engineered feature `num_addon_services`.

---

## Seven Evidence-Based Observations

### 1. Moderate Class Imbalance (`26.54%` Churn)
- **Retained (`No`):** `5,174` customers (**`73.46%`**)
- **Churned (`Yes`):** `1,869` customers (**`26.54%`**)
- **Imbalance ratio:** `2.77 : 1`
- **Implication:** A naive baseline predicting "No churn" for everyone achieves `73.46%` accuracy with `0%` recall on actual churners. Therefore, Phase 3 must use **stratified splitting/CV** and evaluate **Precision, Recall, F1-score, and ROC-AUC** alongside Accuracy.

### 2. Contract Type Shows the Largest Categorical Churn Gap
- **Month-to-month:** **`42.71%`** churn (`1,655 / 3,875` — **`55.02%`** of the customer base, yet **88.55%** of all churners: `1,655 / 1,869`)
- **One year:** **`11.27%`** churn (`166 / 1,473`)
- **Two year:** **`2.83%`** churn (`48 / 1,695`)
- **Association note:** Customers on month-to-month terms are roughly **15× more likely** to appear in the churned group than two-year contract customers (`42.71%` vs. `2.83%`), reflecting both lower switching friction and customer self-selection.

### 3. Early-Tenure Customers Account for Over Half of All Churn
- **Median tenure:** **`10` months** for churned vs. **`38` months** for retained (means: `17.98` vs. `37.57` months; linear correlation with churn: `r = -0.352`).
- **`0–12 mo` band:** **`47.44%`** churn (`1,037 / 2,186` — **55.48%** of all churners in the dataset!).
- **`61–72 mo` band:** **`6.61%`** churn (`93 / 1,407`).
- **Interaction hotspot:** Month-to-month customers in their first year (`0–12 mo`) churn at **`51.35%`** (`n = 1,994`), compared to **`0.0%`** for two-year customers in the same tenure band (`n = 68`).

### 4. Higher Monthly Bills & Fiber Optic Service Track Elevated Churn
- **Median `MonthlyCharges`:** **`$79.65`** (churned) vs. **`$64.43`** (retained); means: **`$74.44`** vs. **`$61.27`** (`r = +0.193`).
- **Monthly charge band peak:** **`$75–95`** shows **`36.33%`** churn (`663 / 1,825`) and **`$95–120`** shows **`32.28%`** (`418 / 1,295`), versus **`10.89%`** in **`$18–35`** (`189 / 1,735`).
- **`InternetService`:** **`Fiber optic`** churns at **`41.89%`** (`1,297 / 3,096`) versus **`18.96%`** for `DSL` (`459 / 2,421`) and **`7.40%`** for phone-only / `No` internet (`113 / 1,526`).
- **TotalCharges paradox:** Churned customers have *lower* cumulative `TotalCharges` (`r = -0.198`, median ~`$704` vs. ~`$1,680`) simply because they leave earlier (`tenure` is shorter), not because low total spend causes churn.

### 5. Electronic Check Users Churn More Than Twice as Often as Auto-Pay Users
- **Electronic check:** **`45.29%`** churn (`1,071 / 2,365` — `33.58%` of customers, yet **57.30%** of all churners: `1,071 / 1,869`).
- **Mailed check:** **`19.11%`** (`308 / 1,612`).
- **Bank transfer (automatic):** **`16.71%`** (`258 / 1,544`).
- **Credit card (automatic):** **`15.24%`** (`232 / 1,522`).
- **Highest-risk multi-factor segment (`n ≥ 100`):** `Month-to-month + Fiber optic + Electronic check` has **`60.37%`** churn (`789 / 1,307` customers!).

### 6. Protective/Support Add-Ons Track Much Lower Churn Than Entertainment Add-Ons
- **`OnlineSecurity`:** `41.77%` (`No`) vs. `14.61%` (`Yes`) — a **`27.16` percentage-point gap**.
- **`TechSupport`:** `41.64%` (`No`) vs. `15.17%` (`Yes`) — a **`26.47` percentage-point gap**.
- **Among `Fiber optic` subscribers specifically:** churn is **`49.37%`** without `TechSupport` (`n = 2,230`) versus **`22.63%`** with `TechSupport` (`n = 866`).
- **Contrast with entertainment add-ons:** `StreamingTV` (`33.52%` vs. `30.07%`, gap `3.45 pp`) and `StreamingMovies` (`33.68%` vs. `29.94%`, gap `3.74 pp`) show minimal difference.
- **Paperless billing:** `Yes` shows `33.57%` vs. `16.33%` for `No` (likely correlated with electronic-check / month-to-month billing preferences).

### 7. Demographic Signal & Fairness Check + Engineered Feature Audit
- **`gender`:** Virtually flat — `Female` **`26.92%`** vs. `Male` **`26.16%`** (0.76 pp difference).
- **Elevated cohorts:** `SeniorCitizen = Yes` (**`41.68%`** vs. **`23.61%`**), `Partner = No` (**`32.96%`** vs. **`19.66%`**), and `Dependents = No` (**`31.28%`** vs. **`15.45%`**).
  - *Ethical note:* Monitor model error rates across demographic groups in Phase 4 so retention outreach stays fair.
- **Engineered feature check (crucial finding for Phase 3):**
  - `avg_monthly_spend` has correlation **`1.00`** (`r = 0.193` with churn, identical to `MonthlyCharges`) — near-redundant with `MonthlyCharges`! We should evaluate dropping or excluding it in Phase 3 to reduce collinearity.
  - `num_addon_services` reveals strong **non-monotonic** structure: **`45.76%`** churn at `1` add-on (`n = 966`) dropping steadily to **`5.28%`** at `6` add-ons (`n = 284`), while `0` add-ons (`21.41%`, `n = 2,219`) mixes phone-only and bare-internet accounts.
