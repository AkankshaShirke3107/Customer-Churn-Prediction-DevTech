"""Intelligent Customer Churn Prediction & Business Decision Support System.

Interactive Streamlit dashboard backed 100% by real saved artifacts:
- `data/processed/telco_churn_clean.csv`
- `models/preprocessor.pkl`, `models/churn_model.pkl`, `models/model_metadata.json`
- `reports/eda_summary.json`, `reports/metrics.json`, `reports/figures/*.png`

Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import CLEAN_DATA_PATH, FIGURES_DIR, METRICS_PATH, REPORTS_DIR
from src.predict import (
    ALLOWED_CATEGORIES,
    DEMO_PROFILES,
    INTERNET_ADDON_COLS,
    ArtifactError,
    LoadedArtifacts,
    load_artifacts,
    predict_churn,
)

EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

st.set_page_config(
    page_title="Customer Churn Decision Support System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle corporate styling (matches matplotlib report palette)
st.markdown(
    """
    <style>
        .main-header {
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(120deg, #1F3B5B 0%, #2C5282 100%);
            color: #FFFFFF;
            margin-bottom: 1.1rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.7rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #E2E8F0;
        }
        .kpi-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1F3B5B;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }
        .kpi-card.risk { border-top-color: #D9534F; }
        .kpi-card.good { border-top-color: #2A9D8F; }
        .kpi-card.warn { border-top-color: #E9A84C; }
        .kpi-label {
            font-size: 0.80rem;
            font-weight: 600;
            color: #52606D;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #102A43;
            margin-top: 0.2rem;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #627D98;
            margin-top: 0.15rem;
        }
        .pred-box {
            padding: 1.15rem 1.3rem;
            border-radius: 12px;
            margin-bottom: 0.8rem;
            border: 1px solid transparent;
        }
        .pred-high {
            background: #FDF2F2;
            border-color: #F5C2C0;
            color: #8A1C1C;
        }
        .pred-med {
            background: #FFF9EB;
            border-color: #F6DFA0;
            color: #7A5200;
        }
        .pred-low {
            background: #EDF9F7;
            border-color: #A7DFD7;
            color: #145B52;
        }
        .disclaimer-box {
            background: #F1F5F9;
            border-left: 4px solid #1F3B5B;
            padding: 0.7rem 0.95rem;
            border-radius: 6px;
            font-size: 0.86rem;
            color: #334E68;
            margin-top: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resource loaders (read strictly from saved project artifacts)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_artifacts() -> LoadedArtifacts:
    return load_artifacts()


@st.cache_data
def get_clean_df() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEAN_DATA_PATH}. Run `python -m src.data_preprocessing`."
        )
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_data
def get_json(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Required report file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def render_kpi_card(label: str, value: str, sub: str = "", tone: str = "") -> None:
    cls = f"kpi-card {tone}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_figure(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: `{path.name}`. Re-run the Phase 2/3 script to regenerate.")


# ---------------------------------------------------------------------------
# Load artifacts once with graceful error reporting
# ---------------------------------------------------------------------------
try:
    artifacts = get_artifacts()
    df_clean = get_clean_df()
    eda_summary = get_json(str(EDA_SUMMARY_PATH))
    metrics_data = get_json(str(METRICS_PATH))
except (ArtifactError, FileNotFoundError, json.JSONDecodeError) as err:
    st.error(f"**Startup Error — Missing or Invalid Project Artifacts**\n\n{err}")
    st.stop()
except Exception as err:
    st.error(f"**Unexpected Error Loading Project Files:** {err}")
    st.stop()

winner_name = metrics_data["selected_model_name"]
winner_entry = next(m for m in metrics_data["models"] if m["model_name"] == winner_name)
winner_test = winner_entry["test"]
winner_cm = winner_test["confusion_matrix"]


# ---------------------------------------------------------------------------
# Header & Sidebar Navigation
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>Intelligent Customer Churn Prediction &amp; Business Decision Support</h1>
        <p>End-to-end ML workflow on the IBM Telco Customer Churn dataset &bull; Real trained artifacts &bull; DevTech IT Solution Assessment</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "Select view:",
        [
            "Overview",
            "EDA & Insights",
            "Model Performance",
            "Live Churn Predictor",
            "Business Recommendations",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("#### Active Model Snapshot")
    st.write(f"**Model:** {winner_name}")
    st.write(f"**Test ROC-AUC:** `{winner_test['roc_auc']:.4f}`")
    st.write(f"**Test Recall:** `{winner_test['recall']*100:.1f}%`")
    st.write(f"**Test F1-Score:** `{winner_test['f1']:.4f}`")
    st.write(f"**Dataset:** `{len(df_clean):,}` customers")
    st.caption(
        "All metrics and predictions are computed from real saved artifacts "
        "in `models/`, `data/processed/`, and `reports/`."
    )


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    st.subheader("Executive Summary")
    st.write(
        "This system predicts which telecom customers are likely to discontinue service "
        "(**Churn = Yes / 1**) and highlights key factors associated with that risk so "
        "retention teams can act thoughtfully rather than reactively."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Customers Analyzed",
            f"{eda_summary['dataset_rows']:,}",
            f"Cleaned 80/20 stratified split ({metrics_data['split']['train_rows']:,} train / {metrics_data['split']['test_rows']:,} test)",
        )
    with c2:
        render_kpi_card(
            "Overall Churn Rate",
            f"{eda_summary['overall_churn_rate_pct']:.2f}%",
            f"{eda_summary['overall_churn_count']:,} churned vs. {eda_summary['overall_retained_count']:,} retained",
            tone="risk",
        )
    with c3:
        render_kpi_card(
            "Selected Model ROC-AUC",
            f"{winner_test['roc_auc']:.4f}",
            f"{winner_name} (CV: {winner_entry['cv']['roc_auc_mean']:.4f})",
            tone="good",
        )
    with c4:
        render_kpi_card(
            "Churners Caught (Recall)",
            f"{winner_test['recall']*100:.1f}%",
            f"{winner_cm['tp']} of {winner_cm['tp'] + winner_cm['fn']} test churners flagged at 0.50",
            tone="warn",
        )

    st.markdown("---")
    left, right = st.columns([1.2, 1.0])

    with left:
        st.markdown("### Problem Definition & Target")
        st.markdown(
            f"""
            - **Business Objective:** Identify at-risk subscribers early so the business can
              prioritize proactive, cost-effective retention outreach.
            - **Target Variable (`Churn`):** Binary outcome — **`Yes` (1)** = customer left
              (positive prediction), **`No` (0)** = customer stayed.
            - **Why Not Accuracy Alone?** A naive model that always predicts `No` achieves
              **`{metrics_data['naive_majority_baseline']['test_accuracy']*100:.2f}%` accuracy**
              while catching **`0%`** of churners. We track **ROC-AUC, Recall, Precision, F1,
              and Confusion Matrix** instead.
            - **Workflow:** Raw Audit → Cleaning (`data/processed/`) → EDA (`notebooks/`) →
              Stratified 5-Fold CV & Feature Ablation (`src/train.py`) → Holdout Evaluation &
              Fairness Audit (`src/evaluate.py`) → Validated Live Inference (`src/predict.py`).
            """
        )

    with right:
        st.markdown("### Quick Snapshot: Contract Risk")
        contract_df = pd.DataFrame(eda_summary["contract_churn"]).rename(
            columns={
                "Contract": "Contract Type",
                "customers": "Customers",
                "churned": "Churned",
                "churn_rate_pct": "Churn Rate (%)",
            }
        )[["Contract Type", "Customers", "Churned", "Churn Rate (%)"]]
        st.dataframe(contract_df, hide_index=True, width="stretch")

        st.markdown(
            f"""
            <div class="disclaimer-box">
                <strong>Responsible Use Note:</strong> Predictions are <em>probabilistic estimates</em>
                derived from IBM's fictional Telco sample dataset (Apache 2.0), not guarantees or causal
                proof. Always combine model alerts with human review before contacting customers.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 2: EDA & INSIGHTS
# ---------------------------------------------------------------------------
elif page == "EDA & Insights":
    st.subheader("Exploratory Data Analysis & Segment Explorer")
    st.write(
        "Explore actual churn rates directly from `telco_churn_clean.csv` using the filters below, "
        "followed by the saved visualizations generated in Phase 2 (`notebooks/churn_analysis.ipynb`)."
    )

    with st.expander("Interactive Segment Filter (Live from Cleaned Dataset)", expanded=True):
        f1, f2, f3 = st.columns(3)
        sel_contract = f1.multiselect(
            "Contract",
            options=ALLOWED_CATEGORIES["Contract"],
            default=ALLOWED_CATEGORIES["Contract"],
        )
        sel_internet = f2.multiselect(
            "Internet Service",
            options=ALLOWED_CATEGORIES["InternetService"],
            default=ALLOWED_CATEGORIES["InternetService"],
        )
        sel_payment = f3.multiselect(
            "Payment Method",
            options=ALLOWED_CATEGORIES["PaymentMethod"],
            default=ALLOWED_CATEGORIES["PaymentMethod"],
        )

        filtered = df_clean[
            df_clean["Contract"].isin(sel_contract)
            & df_clean["InternetService"].isin(sel_internet)
            & df_clean["PaymentMethod"].isin(sel_payment)
        ]

        if filtered.empty:
            st.warning("No customers match the selected filter combination. Select at least one option per filter.")
        else:
            seg_churn = (filtered["Churn"] == "Yes").mean() * 100
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Filtered Customers", f"{len(filtered):,}")
            m2.metric("Churned Customers", f"{int((filtered['Churn'] == 'Yes').sum()):,}")
            m3.metric(
                "Segment Churn Rate",
                f"{seg_churn:.2f}%",
                delta=f"{seg_churn - eda_summary['overall_churn_rate_pct']:+.2f} pp vs overall",
                delta_color="inverse",
            )
            m4.metric("Median Monthly Bill", f"${filtered['MonthlyCharges'].median():.2f}")

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Class Balance & Tenure", "Charges & Core Plans", "Services & Demographics", "Heatmaps & Correlations"]
    )
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            show_figure("01_churn_distribution.png", "Class distribution: 73.46% Retained vs 26.54% Churned.")
        with c2:
            show_figure("02_tenure_analysis.png", "Churned median tenure (10 mo) vs retained (38 mo).")
    with tab2:
        show_figure("03_charges_analysis.png", "Monthly vs cumulative charges and churn rate by bill band.")
        show_figure("04_contract_payment_internet.png", "Contract type, payment method, and internet tier churn rates.")
    with tab3:
        show_figure("05_addon_services_churn.png", "Protective add-ons (OnlineSecurity, TechSupport) vs streaming.")
        show_figure("06_demographics_churn.png", "Demographic churn rates (monitor for fairness).")
    with tab4:
        show_figure("07_segment_heatmaps.png", "Interaction hotspots: Contract x Tenure and Internet x TechSupport.")
        show_figure("08_correlation_and_engineered.png", "Linear correlations & non-linear add-on count pattern.")

    st.caption(
        "Reminder: All EDA charts show observed statistical associations — correlation does not prove causation."
    )


# ---------------------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.subheader("Model Training, Comparison & Diagnostics")
    st.write(
        "Six pipelines (3 model families × default vs. class-weighted) were tuned using **5-fold stratified CV "
        "on the training set only**. The winning model was selected strictly from CV ROC-AUC before touching "
        "the holdout test set (`n = 1,409`)."
    )

    # Full comparison table straight from reports/metrics.json
    rows = []
    for m in metrics_data["models"]:
        rows.append(
            {
                "Model": m["model_name"] + ("  ★" if m["model_name"] == winner_name else ""),
                "CV ROC-AUC": m["cv"]["roc_auc_mean"],
                "Test ROC-AUC": m["test"]["roc_auc"],
                "Test Accuracy": m["test"]["accuracy"],
                "Test Precision": m["test"]["precision"],
                "Test Recall": m["test"]["recall"],
                "Test F1": m["test"]["f1"],
                "Train–Test AUC Gap": m["overfitting_gap"]["roc_auc"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                "CV ROC-AUC": "{:.4f}",
                "Test ROC-AUC": "{:.4f}",
                "Test Accuracy": "{:.4f}",
                "Test Precision": "{:.4f}",
                "Test Recall": "{:.4f}",
                "Test F1": "{:.4f}",
                "Train–Test AUC Gap": "{:+.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown(
        f"""
        **Why `{winner_name}` was selected:** Highest CV ROC-AUC (`{winner_entry['cv']['roc_auc_mean']:.4f}`),
        highest Test ROC-AUC (`{winner_test['roc_auc']:.4f}`), highest Test F1 (`{winner_test['f1']:.4f}`),
        and **`{winner_test['recall']*100:.1f}%` Recall** (`TP={winner_cm['tp']}`, `FN={winner_cm['fn']}`,
        `FP={winner_cm['fp']}`, `TN={winner_cm['tn']}`).  
        **Honest overfitting note:** Its Train–Test AUC gap is `{winner_entry['overfitting_gap']['roc_auc']:+.4f}`
        (mild overfitting vs. Logistic Regression Balanced's `+0.0083`), documented in `reports/phase3_modeling_summary.md`.
        """
    )

    # Interactive threshold lookup from real computed metrics.json table
    st.markdown("### Interactive Decision Threshold Explorer (Holdout Test Set)")
    thresh_list = metrics_data["threshold_analysis"]
    thresh_vals = [t["threshold"] for t in thresh_list]
    picked_t = st.select_slider(
        "Inspect classification threshold trade-off:",
        options=thresh_vals,
        value=0.50,
    )
    t_row = next(t for t in thresh_list if t["threshold"] == picked_t)
    tc1, tc2, tc3, tc4, tc5 = st.columns(5)
    tc1.metric("Precision", f"{t_row['precision']:.3f}")
    tc2.metric("Recall (Churners Caught)", f"{t_row['recall']:.3f}")
    tc3.metric("F1-Score", f"{t_row['f1']:.3f}")
    tc4.metric("False Negatives (Missed)", f"{t_row['fn']}")
    tc5.metric("Flagged Share", f"{t_row['flagged_pct']:.1f}%", f"FP={t_row['fp']}")

    st.markdown("---")
    mt1, mt2, mt3 = st.tabs(
        ["Comparison & Feature Ablation", "Confusion Matrices & Curves", "Importance & Fairness"]
    )
    with mt1:
        show_figure("10_model_comparison.png", "All 6 candidate models and Train vs Test ROC-AUC overfitting audit.")
        show_figure(
            "09_feature_ablation.png",
            f"Feature ablation on X_train CV only. Selected feature set: '{metrics_data['feature_ablation']['selected_feature_set']}'.",
        )
    with mt2:
        show_figure("11_confusion_matrices.png", "Holdout test confusion matrices (best model per family, threshold = 0.50).")
        show_figure("12_roc_and_pr_curves.png", "ROC and Precision-Recall curves on untouched test set.")
    with mt3:
        show_figure("13_feature_importance.png", "Permutation importance (raw features) & model impurity importances.")
        show_figure("14_threshold_and_fairness.png", "Threshold precision/recall curve & demographic Recall/FPR check.")

    with st.expander("View Business Interpretation of False Positives vs. False Negatives"):
        st.markdown(
            f"""
            - **False Positive (`FP = {winner_cm['fp']}` at threshold `0.50`):** Model flags a loyal customer as
              churn risk. Cost = modest outreach/discount spend.
            - **False Negative (`FN = {winner_cm['fn']}` at threshold `0.50`):** Model misses a customer who
              actually leaves. Cost = **lost recurring revenue + higher customer acquisition cost**.
            - Lowering the threshold reduces missed churners (`FN`) at the expense of more outreach (`FP`).
            """
        )


# ---------------------------------------------------------------------------
# PAGE 4: LIVE CHURN PREDICTOR
# ---------------------------------------------------------------------------
elif page == "Live Churn Predictor":
    st.subheader("Live Customer Churn Predictor")
    st.write(
        "Enter customer attributes (or load a realistic demo profile) to score churn probability "
        "using the saved **`Random Forest (Balanced)`** model and inspect the top contributing factors."
    )

    # Preset selector for smooth live assessment demos
    default_profile = DEMO_PROFILES["High-Risk New Fiber Customer"]
    if "predictor_profile" not in st.session_state:
        st.session_state["predictor_profile"] = dict(default_profile)

    st.markdown("**Quick-Load Demo Profile:**")
    pcols = st.columns(len(DEMO_PROFILES))
    for col, (preset_name, preset_data) in zip(pcols, DEMO_PROFILES.items()):
        if col.button(preset_name, width="stretch"):
            st.session_state["predictor_profile"] = dict(preset_data)
            st.rerun()

    profile = st.session_state["predictor_profile"]

    st.markdown("---")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("##### 1. Customer & Account")
        gender = st.selectbox("Gender", ALLOWED_CATEGORIES["gender"], index=ALLOWED_CATEGORIES["gender"].index(profile["gender"]))
        senior = st.selectbox("Senior Citizen", ALLOWED_CATEGORIES["SeniorCitizen"], index=ALLOWED_CATEGORIES["SeniorCitizen"].index(profile["SeniorCitizen"]))
        partner = st.selectbox("Partner", ALLOWED_CATEGORIES["Partner"], index=ALLOWED_CATEGORIES["Partner"].index(profile["Partner"]))
        dependents = st.selectbox("Dependents", ALLOWED_CATEGORIES["Dependents"], index=ALLOWED_CATEGORIES["Dependents"].index(profile["Dependents"]))
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=int(profile["tenure"]), step=1)
        contract = st.selectbox("Contract Type", ALLOWED_CATEGORIES["Contract"], index=ALLOWED_CATEGORIES["Contract"].index(profile["Contract"]))

    with c2:
        st.markdown("##### 2. Services & Connectivity")
        phone = st.selectbox("Phone Service", ALLOWED_CATEGORIES["PhoneService"], index=ALLOWED_CATEGORIES["PhoneService"].index(profile["PhoneService"]))
        if phone == "No":
            multiple_lines = "No phone service"
            st.selectbox("Multiple Lines", ["No phone service"], disabled=True)
        else:
            ml_opts = ["No", "Yes"]
            ml_cur = profile["MultipleLines"] if profile["MultipleLines"] in ml_opts else "No"
            multiple_lines = st.selectbox("Multiple Lines", ml_opts, index=ml_opts.index(ml_cur))

        internet = st.selectbox("Internet Service", ALLOWED_CATEGORIES["InternetService"], index=ALLOWED_CATEGORIES["InternetService"].index(profile["InternetService"]))

        def addon_select(label: str, key: str) -> str:
            if internet == "No":
                st.selectbox(label, ["No internet service"], disabled=True, key=f"dis_{key}")
                return "No internet service"
            opts = ["No", "Yes"]
            cur = profile[key] if profile[key] in opts else "No"
            return st.selectbox(label, opts, index=opts.index(cur), key=f"sel_{key}")

        online_sec = addon_select("Online Security", "OnlineSecurity")
        tech_sup = addon_select("Tech Support", "TechSupport")
        online_bkp = addon_select("Online Backup", "OnlineBackup")
        dev_prot = addon_select("Device Protection", "DeviceProtection")

    with c3:
        st.markdown("##### 3. Streaming, Billing & Threshold")
        stream_tv = addon_select("Streaming TV", "StreamingTV")
        stream_mov = addon_select("Streaming Movies", "StreamingMovies")
        paperless = st.selectbox("Paperless Billing", ALLOWED_CATEGORIES["PaperlessBilling"], index=ALLOWED_CATEGORIES["PaperlessBilling"].index(profile["PaperlessBilling"]))
        payment = st.selectbox("Payment Method", ALLOWED_CATEGORIES["PaymentMethod"], index=ALLOWED_CATEGORIES["PaymentMethod"].index(profile["PaymentMethod"]))
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=float(profile["MonthlyCharges"]), step=1.0, format="%.2f")
        auto_total = st.checkbox("Auto-calculate Total Charges (tenure × monthly)", value=False)
        if auto_total:
            total_charges = round(float(tenure) * float(monthly), 2)
            st.number_input("Total Charges ($)", value=total_charges, disabled=True, format="%.2f")
        else:
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=float(profile["TotalCharges"]), step=10.0, format="%.2f")

        threshold = st.slider(
            "Decision Threshold (Yes if prob ≥ threshold)",
            min_value=0.20,
            max_value=0.80,
            value=0.50,
            step=0.05,
        )

    customer_payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_bkp,
        "DeviceProtection": dev_prot,
        "TechSupport": tech_sup,
        "StreamingTV": stream_tv,
        "StreamingMovies": stream_mov,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total_charges,
    }

    predict_clicked = st.button("Predict Churn Risk", type="primary", width="stretch")

    if predict_clicked or "last_prediction" not in st.session_state:
        try:
            st.session_state["last_prediction"] = predict_churn(
                customer_payload,
                artifacts=artifacts,
                threshold=threshold,
                include_explanation=True,
            )
        except ValueError as ve:
            st.error(f"**Input Validation Error:** {ve}")
            st.stop()
        except Exception as exc:
            st.error(f"**Prediction Error:** Could not score this customer profile ({exc}).")
            st.stop()

    result = st.session_state["last_prediction"]

    # Always show updated threshold/stale hint if user changed inputs without re-clicking
    if result["validated_input"] != {
        k: (int(round(v)) if k == "tenure" else round(float(v), 2) if k in {"MonthlyCharges", "TotalCharges"} else v)
        for k, v in customer_payload.items()
    } or abs(result["threshold_used"] - threshold) > 1e-6:
        st.info("Inputs or threshold changed — click **Predict Churn Risk** above to refresh the score.")

    for w in result["warnings"]:
        st.warning(f"**Input Check:** {w}")

    st.markdown("---")
    r1, r2 = st.columns([1.0, 1.3])

    with r1:
        tier = result["risk_tier"]
        css_cls = "pred-high" if tier == "High Risk" else "pred-med" if tier == "Medium Risk" else "pred-low"
        verdict = "LIKELY TO CHURN (Yes)" if result["prediction"] == "Yes" else "LIKELY TO STAY (No)"
        st.markdown(
            f"""
            <div class="pred-box {css_cls}">
                <div style="font-size:0.85rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;">
                    Prediction &bull; Threshold {result['threshold_used']:.2f}
                </div>
                <div style="font-size:1.75rem;font-weight:800;margin:0.2rem 0;">{verdict}</div>
                <div style="font-size:1.05rem;">
                    Estimated Churn Probability: <strong>{result['churn_probability_pct']:.1f}%</strong>
                    &nbsp;|&nbsp; Tier: <strong>{tier}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(result["churn_probability"], 0.0), 1.0))

        st.markdown("#### Recommended Retention Actions")
        for tip in result["recommendations"]:
            st.markdown(f"- {tip}")

        st.markdown(
            f"""
            <div class="disclaimer-box">
                <strong>Important Disclaimer:</strong> {result['disclaimer']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r2:
        st.markdown("#### Estimated Key Factors Behind This Score")
        st.caption(
            "Single-feature sensitivity estimate: shows how replacing each attribute with a typical "
            "lower-risk reference value shifts this customer's model probability (not causal proof)."
        )
        factors = result["top_factors"]
        if not factors:
            st.info("This profile already matches the low-risk reference values closely.")
        else:
            f_df = pd.DataFrame(factors).sort_values("delta_pp", ascending=True)
            fig, ax = plt.subplots(figsize=(7.0, max(3.2, len(f_df) * 0.46)))
            labels = [f"{r.label}\n({r.current_value} vs {r.reference_value})" for r in f_df.itertuples()]
            colors = ["#D9534F" if v > 0 else "#2A9D8F" for v in f_df["delta_pp"]]
            bars = ax.barh(labels, f_df["delta_pp"], color=colors, height=0.62, edgecolor="white")
            ax.axvline(0, color="#52606D", linewidth=1.1)
            for bar, v in zip(bars, f_df["delta_pp"]):
                offset = 0.5 if v >= 0 else -0.5
                ha = "left" if v >= 0 else "right"
                ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.1f} pp", va="center", ha=ha, fontsize=8.5, fontweight="bold")
            span = max(abs(f_df["delta_pp"]).max() * 1.35, 6.0)
            ax.set_xlim(-span, span)
            ax.set_xlabel("Impact on Churn Probability (percentage points; red = raises risk)")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


# ---------------------------------------------------------------------------
# PAGE 5: BUSINESS RECOMMENDATIONS
# ---------------------------------------------------------------------------
elif page == "Business Recommendations":
    st.subheader("Business Insights, Retention Playbook & Responsible AI")

    contract_map = {r["Contract"]: r for r in eda_summary["contract_churn"]}
    pay_map = {r["PaymentMethod"]: r for r in eda_summary["payment_method_churn"]}
    net_map = {r["InternetService"]: r for r in eda_summary["internet_service_churn"]}
    tenure_map = {r["tenure_band"]: r for r in eda_summary["tenure_band_churn"]}
    addon_map = {r["Feature"]: r for r in eda_summary["addon_service_matrix"]}
    top_seg = eda_summary["top_risk_segments"][0]

    st.markdown("### Six Evidence-Backed Insights (Dataset + Model)")
    st.markdown(
        f"""
        1. **Month-to-month contracts concentrate churn:** `{contract_map['Month-to-month']['churn_rate_pct']:.2f}%`
           churn vs. `{contract_map['One year']['churn_rate_pct']:.2f}%` (1-year) and
           `{contract_map['Two year']['churn_rate_pct']:.2f}%` (2-year). `Contract` is also the **#1 model feature**
           by permutation importance.
        2. **Early tenure (`0–12 mo`) is the highest-risk lifecycle window:** `{tenure_map['0-12 mo']['churn_rate_pct']:.2f}%`
           churn (`{tenure_map['0-12 mo']['churned']:,}` churners) vs. `{tenure_map['61-72 mo']['churn_rate_pct']:.2f}%`
           at `61–72 mo`. `tenure` ranks **#2** in the model.
        3. **Highest-risk multi-factor segment:** `{top_seg['Contract']} + {top_seg['InternetService']} + {top_seg['PaymentMethod']}`
           shows **`{top_seg['churn_rate_pct']:.2f}%`** churn (`{top_seg['churned']:,} / {top_seg['customers']:,}` accounts).
        4. **Fiber optic & higher bills track elevated churn:** Fiber optic churns at
           `{net_map['Fiber optic']['churn_rate_pct']:.2f}%` vs. `{net_map['DSL']['churn_rate_pct']:.2f}%` (DSL)
           and `{net_map['No']['churn_rate_pct']:.2f}%` (phone-only); median monthly bill is
           `${eda_summary['monthly_charges_median_churned']:.2f}` (churned) vs. `${eda_summary['monthly_charges_median_retained']:.2f}` (retained).
        5. **Electronic check users churn far more than auto-pay users:**
           `{pay_map['Electronic check']['churn_rate_pct']:.2f}%` vs.
           `{pay_map['Credit card (automatic)']['churn_rate_pct']:.2f}%` (credit card auto) and
           `{pay_map['Bank transfer (automatic)']['churn_rate_pct']:.2f}%` (bank auto).
        6. **Support/security add-ons show strong retention association:** Customers without `OnlineSecurity`
           churn at `{addon_map['OnlineSecurity']['No (%)']:.2f}%` vs. `{addon_map['OnlineSecurity']['Yes (%)']:.2f}%` with it;
           without `TechSupport`: `{addon_map['TechSupport']['No (%)']:.2f}%` vs. `{addon_map['TechSupport']['Yes (%)']:.2f}%`.
        """
    )

    st.markdown("### Prioritized Retention Playbook")
    playbook = pd.DataFrame(
        [
            {
                "Priority": "1 — High",
                "Target Segment": "Month-to-month + Fiber + Electronic check",
                "Recommended Action": "Proactive value check-in, Tech Support trial, modest 12-month migration offer, autopay incentive",
                "Why Test First?": "A/B test discount size so margin isn't wasted on customers who would stay anyway",
            },
            {
                "Priority": "2 — High",
                "Target Segment": "First-year customers (tenure 0–12 mo)",
                "Recommended Action": "Structured 30/60/90-day onboarding outreach + first-bill clarity review",
                "Why Test First?": "Lower cost than cash discounts; addresses early friction",
            },
            {
                "Priority": "3 — Medium",
                "Target Segment": "Fiber optic without TechSupport / OnlineSecurity",
                "Recommended Action": "Bundle trial of TechSupport / OnlineSecurity during renewal or support calls",
                "Why Test First?": "Higher perceived value; verify causal lift via holdout control group",
            },
            {
                "Priority": "4 — Medium",
                "Target Segment": "Electronic check payers",
                "Recommended Action": "Small one-time credit to enroll in automatic bank transfer or card autopay",
                "Why Test First?": "Distinguish billing friction from underlying intent to cancel",
            },
            {
                "Priority": "5 — Monitor",
                "Target Segment": "One-year / two-year renewals",
                "Recommended Action": "Calendar-based renewal outreach (do not rely solely on 0.50 model cutoff)",
                "Why Test First?": "Model recall is low on long-term contracts due to low base churn",
            },
        ]
    )
    st.dataframe(playbook, hide_index=True, width="stretch")

    st.markdown("### How to Use the Model & Why Human Review Is Essential")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **Operational Workflow:**
            - Score active accounts weekly/monthly into **High / Medium / Low** risk tiers.
            - Route **top-risk accounts** to customer-success teams with the suggested talking points.
            - Track **true lift** using a small holdout control group before scaling expensive discounts.
            - Monitor data drift, prediction distribution, and calibration quarterly.
            """
        )
    with col_b:
        st.markdown(
            """
            **Why Human Review & Caution Matter:**
            - **Correlation ≠ causation:** Features indicate *risk*, not guaranteed causes.
            - **Missing context:** Outages, support tickets, competitor promos, and financial hardship are unobserved.
            - **Fairness:** `SeniorCitizen = Yes` showed a higher False Positive Rate (`0.452` vs. `0.233`), so outreach must stay helpful and non-intrusive.
            - **Dataset constraint:** Fictional static sample (`7,043` rows) without timestamps — retrain on real company history before production use.
            """
        )
