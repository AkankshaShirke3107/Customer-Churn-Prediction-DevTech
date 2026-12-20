# Phase 3 Summary: Feature Engineering, Model Development & Evaluation

All numbers in this document come directly from running:
- `python -m src.train` → [training_summary.json](training_summary.json) & `models/`
- `python -m src.evaluate` → [metrics.json](metrics.json), [model_evaluation.txt](model_evaluation.txt), and `reports/figures/09_*.png`–`14_*.png`

---

## 1. Anti-Leakage Design & Data Splitting

- **Canonical split:** Stratified **80/20** split with `RANDOM_STATE = 42`:
  - **Training set (`X_train`):** `5,634` rows (`1,495` churned, **`26.54%`**)
  - **Holdout test set (`X_test`):** `1,409` rows (`374` churned, **`26.54%`**)
- **Strict isolation:** `X_test` was **never** touched during feature ablation, imputation, scaling, one-hot encoding, hyperparameter tuning, or final model selection. Every transformer sits inside a scikit-learn `Pipeline` fitted solely on training folds during 5-fold `StratifiedKFold` cross-validation.
- **Naive benchmark:** Predicting `"No"` for every customer gives **`73.46%` Accuracy**, **`0.0000` Recall**, **`0.0000` F1**, and **`0.5000` ROC-AUC**. This proves why accuracy alone is misleading.

---

## 2. Feature Engineering & Ablation Study (Train Set CV Only)

In Phase 2, we flagged that `avg_monthly_spend` (`TotalCharges / tenure`) was nearly identical to `MonthlyCharges` (train-set correlation **`r = 0.9963`**). We ran a formal 5-fold CV ablation comparing three feature sets across both `LogisticRegression` and `RandomForest`:

| Feature Set | LogReg CV AUC | LogReg CV F1 | RF CV AUC | RF CV F1 | Mean CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`base`** (3 raw numeric + 16 categorical) | **0.8462** | 0.5932 | **0.8462** | **0.5826** | **0.8462** |
| `base_plus_addon` (+ `num_addon_services`) | 0.8462 | 0.5929 | 0.8449 | 0.5778 | 0.8456 |
| `base_plus_both` (+ `num_addon_services`, `avg_monthly_spend`) | 0.8457 | 0.5934 | 0.8459 | 0.5759 | 0.8458 |

**Decision — Kept `base` (19 original input features; dropped both engineered features):**
- **`avg_monthly_spend` removed:** Near-perfect redundancy with `MonthlyCharges` (`r = 0.9963`) caused mild collinearity and zero AUC gain.
- **`num_addon_services` removed:** Although useful for EDA storytelling, it is a deterministic sum of 6 existing binary columns. Including it did not help Logistic Regression and slightly *lowered* Random Forest CV ROC-AUC (`0.8462 → 0.8449`) and F1 (`0.5826 → 0.5778`) by competing with individual high-signal add-ons (`OnlineSecurity`, `TechSupport`) during random feature subsampling.

*(Keeping Phase 1–2 code intact while recording an honest evidence-based removal is strong ML practice — feature engineering only stays if validation proves it helps!)*

---

## 3. Model Comparison & Class Weighting (CV + Untouched Test Set)

We trained and tuned **3 model families** in both **default** and **`class_weight="balanced"`** variants using 5-fold stratified `GridSearchCV` (refitting on `roc_auc`):

| Model | Best Hyperparameters | CV ROC-AUC (± std) | Test ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Train–Test AUC Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Default) | `C=5.0` | 0.8464 ± 0.0128 | 0.8415 | **0.8055** | 0.6572 | 0.5588 | 0.6040 | **+0.0080** |
| Logistic Regression (Balanced) | `C=5.0` | 0.8462 ± 0.0127 | 0.8411 | 0.7395 | 0.5060 | 0.7834 | 0.6149 | +0.0083 |
| Decision Tree (Default) | `depth=5, leaf=40, split=20` | 0.8294 ± 0.0108 | 0.8266 | 0.7956 | 0.6405 | 0.5241 | 0.5765 | +0.0253 |
| Decision Tree (Balanced) | `depth=5, leaf=10, split=40` | 0.8298 ± 0.0143 | 0.8319 | 0.7551 | 0.5270 | 0.7567 | 0.6213 | +0.0198 |
| Random Forest (Default) | `n=300, depth=6, leaf=10` | 0.8477 ± 0.0102 | 0.8425 | 0.7999 | **0.6797** | 0.4652 | 0.5524 | +0.0250 |
| **Random Forest (Balanced)** ✅ | **`n=150, depth=10, leaf=10`** | **0.8481 ± 0.0094** | **0.8434** | 0.7566 | 0.5273 | **0.7995** | **0.6355** | +0.0530 |

### Why Class Weighting Matters Here
Compare `Random Forest (Default)` vs. `Random Forest (Balanced)`:
- **Default** achieves higher Accuracy (`0.7999`) and Precision (`0.6797`), **but misses `53.5%` of churners** (`Recall = 0.4652`).
- **Balanced** penalizes misclassifying minority churners proportionally during training — lifting Recall from `0.4652` to **`0.7995`**, F1 from `0.5524` to **`0.6355`**, and ROC-AUC to **`0.8434`**.

---

## 4. Final Model Selection & Business Justification

**Selected model:** **`Random Forest (Balanced)`** (selected strictly from training CV ROC-AUC, then confirmed on the untouched test set).

- **Beats all models on ranking & churn detection:** Highest CV ROC-AUC (`0.8481`), highest Test ROC-AUC (`0.8434`), highest Test PR-AUC (`0.6499`), highest Test F1 (`0.6355`), and highest Test Recall (`0.7995`).
- **Confusion Matrix on Holdout Test Set (`n = 1,409`, threshold = `0.50`):**
  - **TN = `767`** (correctly identified loyal customers)
  - **FP = `268`** (false alarms — predicted churn, actually stayed → wasted outreach/discount cost)
  - **FN = `75`** (missed churners — predicted stay, actually left → **lost recurring revenue & higher acquisition cost**)
  - **TP = `299`** (correctly caught churners — actionable retention opportunities!)
- **Honest overfitting check:** `Random Forest (Balanced)` shows a **moderate Train–Test ROC-AUC gap of `+0.0530`** (`F1` gap `+0.0485`, `Acc` gap `+0.0338`). While not severe, it is wider than `Logistic Regression (Balanced)` (`+0.0083`). In future work, tighter tree regularization (`max_depth=7–8` or higher `min_samples_leaf`) could be tested; keeping Logistic Regression as a low-variance runner-up (`Test AUC = 0.8411`) is a great interview talking point.

### Decision Threshold Flexibility
At threshold `0.50`, the model flags `40.2%` of customers (`567 / 1,409`), catching `299 / 374` churners (**`79.95%` Recall**).
- Lowering to **`0.40`** catches **`85.56%`** of churners (`FN` drops from `75 → 54`), but increases outreach volume (`47.4%` flagged, `FP` rises to `348`).
- Raising to **`0.55`** maximizes F1 (**`0.6417`**) with `36.0%` flagged (`Recall = 75.67%`, `Precision = 55.71%`).
*(Threshold choice should be driven by actual retention-offer cost vs. customer lifetime value.)*

---

## 5. Key Drivers & Fairness / Segment Audit

### Top Predictive Features (Permutation Importance on Test ROC-AUC)
1. **`Contract`** (`+0.06285` drop) — dominant predictor
2. **`tenure`** (`+0.02645` drop)
3. **`TotalCharges`** (`+0.01464` drop)
4. **`InternetService`** (`+0.01432` drop)
5. **`OnlineSecurity`** (`+0.00707` drop)
6. **`TechSupport`** (`+0.00325` drop)
7. **`PaymentMethod`** (`+0.00258` drop)
8. **`MonthlyCharges`** (`+0.00161` drop)

*(Impurity importances in `13_feature_importance.png` echo the exact same core drivers: `Contract_Month-to-month`, `tenure`, `TotalCharges`, `TechSupport_No`, `OnlineSecurity_No`, `Contract_Two year`, `MonthlyCharges`, `InternetService_Fiber optic`, `PaymentMethod_Electronic check`.)*

### Fairness & Segment Error-Rate Check (`threshold = 0.50`)
- **`gender`:** Fairly balanced (`Female`: `AUC 0.8465`, `FPR 0.239`, `Rec 0.782`; `Male`: `AUC 0.8413`, `FPR 0.277`, `Rec 0.818`).
- **`SeniorCitizen`:** Notable gap — `Yes` (`n=222`, actual churn `44.1%`) has higher Recall (`0.898`) but **nearly double the False Positive Rate (`0.452` vs. `0.233`)** and lower AUC (`0.7797` vs. `0.8452`). Because base churn differs, outreach should stay positive/helpful (never punitive).
- **Contract segments:** Because `One year` (`12.0%` churn) and `Two year` (`2.7%` churn) accounts rarely cross `0.50` probability, Recall is low there (`0.139` and `0.000`). If the business specifically wants to monitor long-term contract renewals, segment-specific monitoring or lower thresholds should be reviewed manually.

---

## 6. Saved Artifacts & Limitations

- **Saved artifacts (`models/`):**
  - `models/preprocessor.pkl` — fitted `ColumnTransformer` (fit on `X_train` only)
  - `models/churn_model.pkl` — fitted `RandomForestClassifier` (`Balanced`, `n=150, depth=10, leaf=10`)
  - `models/model_metadata.json` — exact features, params, CV metrics, sklearn version (`1.10.0`)
  - `models/all_candidates.pkl` — all 6 fitted candidate pipelines for reproducible evaluation
- **Key limitations:** Fictional static dataset (no timestamp for temporal drift testing); missing behavioral/service data (outages, complaints, competitor offers); correlation ≠ causation; mild overfitting gap (`+0.0530`) on Random Forest; harmless `scikit-learn 1.10` deprecation warning for `LogisticRegression(C=...)` (`alpha=1/C` in future versions).
