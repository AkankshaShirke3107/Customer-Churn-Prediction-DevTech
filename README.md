# Intelligent Customer Churn Prediction & Business Decision Support System

End-to-end, reproducible machine learning solution built for the **DevTech IT Solution Pvt. Ltd. — AI/ML Ability Assessment Task**.

The system predicts which telecom customers are likely to discontinue service (**`Churn = Yes` / `1`**), estimates churn probability, surfaces key risk factors, evaluates fairness and overfitting, and presents actionable business insights through an interactive **Streamlit** dashboard.

---

## Project Architecture

```text
Customer_Churn_Prediction_DevTech/
├── data/
│   ├── raw/
│   │   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Untouched raw IBM Telco CSV (7,043 x 21)
│   │   └── DATASET_SOURCE.md                      # Source URL, license & attribution note
│   └── processed/
│       └── telco_churn_clean.csv                  # Cleaned dataset (7,043 x 20)
├── notebooks/
│   └── churn_analysis.ipynb                       # Executed EDA notebook with plots & findings
├── src/
│   ├── __init__.py
│   ├── config.py                                  # Shared paths, feature lists, seed, split ratio
│   ├── data_preprocessing.py                      # Audit, cleaning, feature helper & ColumnTransformer
│   ├── train.py                                   # Stratified split, CV ablation, 6-model GridSearchCV
│   ├── evaluate.py                                # Holdout metrics, plots, threshold & fairness audit
│   └── predict.py                                 # Validated inference + local sensitivity explanations
├── models/
│   ├── preprocessor.pkl                           # Fitted ColumnTransformer (train-only fit)
│   ├── churn_model.pkl                            # Winning classifier: Random Forest (Balanced)
│   ├── all_candidates.pkl                         # All 6 fitted candidate pipelines
│   └── model_metadata.json                        # Feature schema, params, CV score, sklearn version
├── reports/
│   ├── figures/                                   # 14 PNG figures (01-08 EDA, 09-14 Evaluation)
│   ├── data_quality_summary.json                  # Raw & cleaned audit logs
│   ├── eda_summary.json                           # Verified EDA metrics
│   ├── eda_findings.md                            # 7 evidence-based EDA observations
│   ├── training_summary.json                      # Split metadata, ablation & CV results
│   ├── metrics.json                               # Holdout metrics consumed live by app.py
│   ├── model_evaluation.txt                       # Human-readable evaluation summary
│   └── phase3_modeling_summary.md                 # Beginner-friendly modeling walkthrough
├── app.py                                         # Interactive 5-page Streamlit dashboard
├── requirements.txt                               # Python dependencies
└── .gitignore
```

---

## Dataset Source & License

- **Dataset:** IBM Telco Customer Churn (fictional sample telecom dataset, `7,043` customers, `21` raw columns)
- **Official Repository:** https://github.com/IBM/telco-customer-churn-on-icp4d
- **Direct CSV URL:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **License:** Apache License 2.0 (see [data/raw/DATASET_SOURCE.md](data/raw/DATASET_SOURCE.md))
- **Privacy Note:** Contains synthetic/fictional sample accounts only (no real PII). `customerID` is excluded before modeling.

---

## Environment Setup & Execution

### 1. Clone / Open Project & Create Virtual Environment (Python 3.13+)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Reproducible ML Pipeline

```powershell
# Phase 1: Audit and clean raw data -> data/processed/telco_churn_clean.csv
python -m src.data_preprocessing

# Phase 2 (optional re-execution): Execute EDA notebook & regenerate figures 01-08
python -m nbconvert --to notebook --execute --inplace notebooks/churn_analysis.ipynb

# Phase 3: Feature ablation, stratified 5-fold CV tuning & save models/
python -m src.train

# Phase 3: Holdout test evaluation, fairness audit & figures 09-14
python -m src.evaluate

# Phase 4: CLI smoke test for validated inference
python -m src.predict
```

### 3. Launch the Interactive Streamlit Dashboard

```powershell
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

> **Note:** Pre-generated cleaned data, executed notebook outputs, trained models, evaluation reports, and all 14 figures are already saved in the repo, so you can launch `streamlit run app.py` immediately after installing `requirements.txt`.

---

## Key Verified Results Summary

### Data Quality & EDA
- **Target balance:** `5,174` Retained (**`73.46%`**) vs. `1,869` Churned (**`26.54%`**) — `2.77 : 1` imbalance.
- **Data cleaning:** `11` blank `TotalCharges` entries (all `tenure == 0`) coerced to numeric and filled with `0.0`; `SeniorCitizen` mapped `0/1 → No/Yes`; `customerID` dropped (`22` matching profiles with distinct IDs retained).
- **Highest-risk multi-factor segment (`n ≥ 100`):** `Month-to-month + Fiber optic + Electronic check` (**`60.37%`** churn, `789 / 1,307`).
- Full EDA details: [reports/eda_findings.md](reports/eda_findings.md).

### Feature Ablation & Holdout Test Evaluation (`n = 1,409`, threshold = `0.50`)
- **`avg_monthly_spend`** (`r = 0.9963` with `MonthlyCharges`) and **`num_addon_services`** were dropped after 5-fold CV ablation showed the base 19 features achieved the highest mean CV ROC-AUC (`0.8462` vs. `0.8456` / `0.8458`).
- Naive majority-class baseline: Accuracy `0.7346`, Recall `0.0000`, F1 `0.0000`, ROC-AUC `0.5000`.

| Model | CV AUC | Test AUC | Test Acc | Test Prec | Test Rec | Test F1 | Train–Test AUC Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Default) | 0.8464 | 0.8415 | **0.8055** | 0.6572 | 0.5588 | 0.6040 | +0.0080 |
| Logistic Regression (Balanced) | 0.8462 | 0.8411 | 0.7395 | 0.5060 | 0.7834 | 0.6149 | +0.0083 |
| Decision Tree (Default) | 0.8294 | 0.8266 | 0.7956 | 0.6405 | 0.5241 | 0.5765 | +0.0253 |
| Decision Tree (Balanced) | 0.8298 | 0.8319 | 0.7551 | 0.5270 | 0.7567 | 0.6213 | +0.0198 |
| Random Forest (Default) | 0.8477 | 0.8425 | 0.7999 | **0.6797** | 0.4652 | 0.5524 | +0.0250 |
| **Random Forest (Balanced)** | **0.8481** | **0.8434** | 0.7566 | 0.5273 | **0.7995** | **0.6355** | +0.0530 |

- **Winning Confusion Matrix:** `TN = 767`, `FP = 268`, `FN = 75`, `TP = 299`.
- **Top drivers (Permutation Importance on Test ROC-AUC):** `Contract`, `tenure`, `TotalCharges`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `MonthlyCharges`.
- Full evaluation report: [reports/model_evaluation.txt](reports/model_evaluation.txt) & [reports/phase3_modeling_summary.md](reports/phase3_modeling_summary.md).

---

## Dashboard Pages (`app.py`)

1. **Overview:** Problem definition, live KPIs, contract churn snapshot, and responsible-use disclaimer.
2. **EDA & Insights:** Live interactive segment filters + all 8 Phase 2 figures.
3. **Model Performance:** 6-model table, interactive probability threshold explorer, confusion matrices, ROC/PR curves, feature importance, and fairness audit (`09`–`14`).
4. **Live Churn Predictor:** Demo preset buttons, logical form validation, decision threshold slider, prediction badge & probability meter, local single-feature sensitivity chart, tailored retention suggestions, and uncertainty disclaimer.
5. **Business Recommendations:** Six evidence-backed insights, prioritized retention playbook, operational workflow, human-in-the-loop guidance, and limitations.

---

## Limitations, Ethics & Disclaimers

- **Probabilistic estimates only:** Predicted probabilities are not guarantees that a customer will churn or stay.
- **Correlation ≠ causation:** All EDA and sensitivity explanations reflect statistical associations, not proven causal effects. Test retention offers with A/B experiments before broad rollout.
- **Dataset constraints:** Fictional, static dataset without timestamps (cannot measure temporal drift) and missing real-world factors such as outages, support tickets, and competitor offers.
- **Fairness note:** At threshold `0.50`, `SeniorCitizen = Yes` showed higher False Positive Rate (`0.452` vs. `0.233`), and long-term contract churners rarely cross `0.50`. Retention actions should stay positive and involve human review.
- **Overfitting note:** `Random Forest (Balanced)` has a moderate Train–Test AUC gap (`+0.0530`), wider than `Logistic Regression (Balanced)` (`+0.0083`).

---

## Acknowledgements & AI Assistance Disclosure

- **Dataset:** IBM Sample Dataset (`IBM/telco-customer-churn-on-icp4d`, Apache License 2.0).
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `streamlit`, `jupyter`, `nbconvert`.
- **AI Assistance Disclosure:** In accordance with DevTech IT Solution's submission guidelines, an AI coding assistant was used during architecture planning, boilerplate scaffolding, script authoring, chart layout refinement, and documentation drafting. All datasets, preprocessing decisions, model metrics, saved artifacts, and dashboard outputs were executed, verified, and reviewed locally in this repository's `.venv` environment before submission.
