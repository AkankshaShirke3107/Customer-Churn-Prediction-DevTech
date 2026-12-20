"""Reproducible, leak-free model training pipeline for Telco Customer Churn.

Workflow (strictly prevents data leakage):
1. Load cleaned data (`data/processed/telco_churn_clean.csv`) and compute
   deterministic, row-level engineered features (`num_addon_services`,
   `avg_monthly_spend`).
2. Create ONE stratified 80/20 train/test split using RANDOM_STATE = 42.
   The test set is locked away and NEVER used during feature ablation,
   hyperparameter tuning, or model selection.
3. Run a 5-fold stratified CV feature-ablation study on X_train to test
   whether `num_addon_services` helps and whether `avg_monthly_spend`
   (r = 1.00 with MonthlyCharges) adds any value or should be removed.
4. Train and tune Logistic Regression, Decision Tree, and Random Forest
   (both default and class_weight='balanced' variants) inside sklearn
   Pipelines using 5-fold StratifiedKFold GridSearchCV.
5. Select the winning model strictly from CV ROC-AUC (secondary tie-breaker:
   CV F1), save fitted `models/preprocessor.pkl`, `models/churn_model.pkl`,
   `models/all_candidates.pkl`, `models/model_metadata.json`, and
   `reports/training_summary.json`.

Run:
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    CLEAN_DATA_PATH,
    CV_FOLDS,
    MODELS_DIR,
    MODEL_PATH,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_preprocessing import add_engineered_features, encode_target

ALL_CANDIDATES_PATH = MODELS_DIR / "all_candidates.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
TRAINING_SUMMARY_PATH = REPORTS_DIR / "training_summary.json"

SCORING = {
    "roc_auc": "roc_auc",
    "f1": "f1",
    "recall": "recall",
    "precision": "precision",
    "accuracy": "accuracy",
}


def load_modeling_data(
    path: Path = CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load cleaned data, attach deterministic row-level features, and encode target."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run `python -m src.data_preprocessing` first."
        )
    df = pd.read_csv(path)
    df = add_engineered_features(df)
    y = encode_target(df[TARGET_COLUMN])
    X = df.drop(columns=[TARGET_COLUMN])
    return X, y


def get_split(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform the single canonical stratified train/test split."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def make_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """Create an *unfitted* ColumnTransformer for the given feature subsets."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def run_feature_ablation(
    X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold
) -> tuple[dict[str, Any], list[str], str]:
    """Compare feature subsets strictly on X_train using 5-fold stratified CV.

    Checks:
    - `base`: raw numeric (tenure, MonthlyCharges, TotalCharges) + categoricals
    - `base_plus_addon`: adds `num_addon_services`
    - `base_plus_both`: adds `num_addon_services` AND `avg_monthly_spend`
    """
    feature_sets = {
        "base": list(NUMERIC_FEATURES),
        "base_plus_addon": list(NUMERIC_FEATURES) + ["num_addon_services"],
        "base_plus_both": list(NUMERIC_FEATURES)
        + ["num_addon_services", "avg_monthly_spend"],
    }

    # Check exact correlation between MonthlyCharges and avg_monthly_spend on TRAIN ONLY
    train_corr = float(X_train["MonthlyCharges"].corr(X_train["avg_monthly_spend"]))
    max_abs_diff = float(
        (X_train["MonthlyCharges"] - X_train["avg_monthly_spend"]).abs().max()
    )

    ablation_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: list[dict[str, Any]] = []
    print("\n" + "=" * 72)
    print("STEP 1: FEATURE SET ABLATION STUDY (5-FOLD STRATIFIED CV ON X_TRAIN ONLY)")
    print("=" * 72)
    print(
        f"Train-set correlation(MonthlyCharges, avg_monthly_spend) = {train_corr:.6f} "
        f"(max |$diff| = ${max_abs_diff:.2f})"
    )

    for set_name, num_cols in feature_sets.items():
        cols = num_cols + list(CATEGORICAL_FEATURES)
        for model_name, estimator in ablation_models.items():
            pipe = Pipeline(
                steps=[
                    ("preprocessor", make_preprocessor(num_cols, CATEGORICAL_FEATURES)),
                    ("classifier", estimator),
                ]
            )
            cv_res = cross_validate(
                pipe,
                X_train[cols],
                y_train,
                cv=cv,
                scoring=["roc_auc", "f1", "recall"],
                n_jobs=-1,
            )
            entry = {
                "feature_set": set_name,
                "numeric_features": num_cols,
                "model": model_name,
                "cv_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 5),
                "cv_roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 5),
                "cv_f1_mean": round(float(cv_res["test_f1"].mean()), 5),
                "cv_recall_mean": round(float(cv_res["test_recall"].mean()), 5),
            }
            # Inspect max coefficient magnitude on LogReg for collinearity check
            if model_name == "LogisticRegression":
                pipe.fit(X_train[cols], y_train)
                coefs = pipe.named_steps["classifier"].coef_.ravel()
                entry["logreg_max_abs_coef"] = round(float(np.abs(coefs).max()), 4)
            results.append(entry)
            print(
                f"  {set_name:<16} | {model_name:<18} | "
                f"ROC-AUC={entry['cv_roc_auc_mean']:.4f} +/- {entry['cv_roc_auc_std']:.4f} | "
                f"F1={entry['cv_f1_mean']:.4f} | Recall={entry['cv_recall_mean']:.4f}"
                + (
                    f" | max|coef|={entry['logreg_max_abs_coef']:.3f}"
                    if "logreg_max_abs_coef" in entry
                    else ""
                )
            )

    # Transparent, principled selection rule:
    # 1. Remove `avg_monthly_spend` if |corr| >= 0.99 and it does not improve mean CV ROC-AUC
    #    by more than 0.001 over `base_plus_addon`.
    # 2. Retain `num_addon_services` if `base_plus_addon` matches or improves mean CV ROC-AUC
    #    across the two ablation models (within tolerance -0.0005, preferring domain feature).
    df_res = pd.DataFrame(results)
    mean_auc = df_res.groupby("feature_set")["cv_roc_auc_mean"].mean().to_dict()
    mean_f1 = df_res.groupby("feature_set")["cv_f1_mean"].mean().to_dict()

    drop_avg_spend = (
        abs(train_corr) >= 0.99
        and (mean_auc["base_plus_both"] - mean_auc["base_plus_addon"]) <= 0.001
    )

    if not drop_avg_spend:
        selected_set = "base_plus_both"
        rationale = (
            "`avg_monthly_spend` improved CV ROC-AUC by >0.001 despite high correlation "
            "with MonthlyCharges, so both engineered features were retained."
        )
    elif mean_auc["base_plus_addon"] >= mean_auc["base"] - 0.0005:
        selected_set = "base_plus_addon"
        rationale = (
            f"Removed `avg_monthly_spend` because train-set correlation with `MonthlyCharges` "
            f"is {train_corr:.4f} (near-identical) and adding it did not meaningfully improve "
            f"mean CV ROC-AUC ({mean_auc['base_plus_both']:.4f} vs {mean_auc['base_plus_addon']:.4f}). "
            f"Retained `num_addon_services` because it preserves strong domain interpretability "
            f"and matches/improves CV ROC-AUC ({mean_auc['base_plus_addon']:.4f} vs {mean_auc['base']:.4f})."
        )
    else:
        selected_set = "base"
        rationale = (
            f"Removed both engineered features: `avg_monthly_spend` is redundant (r={train_corr:.4f}) "
            f"and `num_addon_services` did not improve mean CV ROC-AUC "
            f"({mean_auc['base_plus_addon']:.4f} vs {mean_auc['base']:.4f})."
        )

    selected_numeric = feature_sets[selected_set]
    print(f"\n[Feature Decision] Selected set: '{selected_set}'")
    print(f"  Rationale: {rationale}")

    ablation_summary = {
        "train_corr_monthly_vs_avg_spend": round(train_corr, 6),
        "train_max_abs_diff_dollars": round(max_abs_diff, 2),
        "results": results,
        "mean_cv_roc_auc_by_set": {k: round(v, 5) for k, v in mean_auc.items()},
        "mean_cv_f1_by_set": {k: round(v, 5) for k, v in mean_f1.items()},
        "selected_feature_set": selected_set,
        "selected_numeric_features": selected_numeric,
        "dropped_engineered_features": [
            f for f in ["num_addon_services", "avg_monthly_spend"] if f not in selected_numeric
        ],
        "retained_engineered_features": [
            f for f in ["num_addon_services", "avg_monthly_spend"] if f in selected_numeric
        ],
        "rationale": rationale,
    }
    return ablation_summary, selected_numeric, selected_set


def build_candidate_specs() -> dict[str, tuple[Any, dict[str, Any]]]:
    """Define the 3 required model families in both default and class-balanced variants."""
    return {
        "Logistic Regression (Default)": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"classifier__C": [0.01, 0.1, 0.5, 1.0, 5.0]},
        ),
        "Logistic Regression (Balanced)": (
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            {"classifier__C": [0.01, 0.1, 0.5, 1.0, 5.0]},
        ),
        "Decision Tree (Default)": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "classifier__max_depth": [3, 5, 7, 10],
                "classifier__min_samples_leaf": [10, 20, 40],
                "classifier__min_samples_split": [20, 40],
            },
        ),
        "Decision Tree (Balanced)": (
            DecisionTreeClassifier(
                class_weight="balanced", random_state=RANDOM_STATE
            ),
            {
                "classifier__max_depth": [3, 5, 7, 10],
                "classifier__min_samples_leaf": [10, 20, 40],
                "classifier__min_samples_split": [20, 40],
            },
        ),
        "Random Forest (Default)": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, 14],
                "classifier__min_samples_leaf": [4, 10],
            },
        ),
        "Random Forest (Balanced)": (
            RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, 14],
                "classifier__min_samples_leaf": [4, 10],
            },
        ),
    }


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    """Strip pipeline prefix for readable JSON storage."""
    return {k.replace("classifier__", ""): v for k, v in params.items()}


def main() -> None:
    """Execute full Phase 3 training, ablation, tuning, and artifact saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_modeling_data()
    X_train, X_test, y_train, y_test = get_split(X, y)

    print("=" * 72)
    print("CANONICAL STRATIFIED TRAIN / TEST SPLIT")
    print("=" * 72)
    print(f"Total rows: {len(X):,} | Positive class ({POSITIVE_LABEL}=1): {int(y.sum()):,} ({y.mean()*100:.2f}%)")
    print(f"Train set : {len(X_train):,} ({len(X_train)/len(X)*100:.1f}%) | churn rate = {y_train.mean()*100:.2f}%")
    print(f"Test set  : {len(X_test):,} ({len(X_test)/len(X)*100:.1f}%) | churn rate = {y_test.mean()*100:.2f}%")
    print(f"CV scheme : {CV_FOLDS}-fold StratifiedKFold (shuffle=True, random_state={RANDOM_STATE})")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Step 1: Feature ablation strictly on X_train
    ablation_summary, selected_numeric, selected_set = run_feature_ablation(
        X_train, y_train, cv
    )
    selected_features = selected_numeric + list(CATEGORICAL_FEATURES)

    # Step 2: Train & tune all 6 candidate pipelines strictly on X_train
    print("\n" + "=" * 72)
    print("STEP 2: MODEL TUNING WITH 5-FOLD STRATIFIED GRIDSEARCHCV (X_TRAIN ONLY)")
    print("=" * 72)

    specs = build_candidate_specs()
    fitted_candidates: dict[str, Pipeline] = {}
    cv_records: list[dict[str, Any]] = []

    for name, (estimator, param_grid) in specs.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(selected_numeric, CATEGORICAL_FEATURES)),
                ("classifier", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring=SCORING,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=True,
        )
        grid.fit(X_train[selected_features], y_train)
        best_idx = grid.best_index_

        record = {
            "model_name": name,
            "family": name.split(" (")[0],
            "class_weight": "balanced" if "(Balanced)" in name else "default",
            "best_params": _clean_params(grid.best_params_),
            "cv_roc_auc_mean": round(float(grid.cv_results_["mean_test_roc_auc"][best_idx]), 5),
            "cv_roc_auc_std": round(float(grid.cv_results_["std_test_roc_auc"][best_idx]), 5),
            "cv_train_roc_auc_mean": round(float(grid.cv_results_["mean_train_roc_auc"][best_idx]), 5),
            "cv_f1_mean": round(float(grid.cv_results_["mean_test_f1"][best_idx]), 5),
            "cv_recall_mean": round(float(grid.cv_results_["mean_test_recall"][best_idx]), 5),
            "cv_precision_mean": round(float(grid.cv_results_["mean_test_precision"][best_idx]), 5),
            "cv_accuracy_mean": round(float(grid.cv_results_["mean_test_accuracy"][best_idx]), 5),
        }
        cv_records.append(record)
        fitted_candidates[name] = grid.best_estimator_

        print(
            f"  {name:<32} | CV AUC={record['cv_roc_auc_mean']:.4f} +/- {record['cv_roc_auc_std']:.4f} "
            f"| F1={record['cv_f1_mean']:.4f} | Rec={record['cv_recall_mean']:.4f} "
            f"| Prec={record['cv_precision_mean']:.4f} | Acc={record['cv_accuracy_mean']:.4f}"
        )
        print(f"      Best params: {record['best_params']}")

    # Step 3: Select final model STRICTLY from CV metrics (never touching test set!)
    # Primary: CV ROC-AUC; tie-breaker: CV F1-score.
    cv_sorted = sorted(
        cv_records,
        key=lambda r: (r["cv_roc_auc_mean"], r["cv_f1_mean"]),
        reverse=True,
    )
    winner_record = cv_sorted[0]
    winner_name = winner_record["model_name"]
    winner_pipe = fitted_candidates[winner_name]

    # Note best-balanced vs best-overall so evaluate.py & docs can highlight threshold trade-off
    print("\n" + "=" * 72)
    print("FINAL MODEL SELECTION (BASED STRICTLY ON TRAINING CV — TEST SET UNTOUCHED)")
    print("=" * 72)
    print(f"Selected Model : {winner_name}")
    print(f"CV ROC-AUC     : {winner_record['cv_roc_auc_mean']:.4f} +/- {winner_record['cv_roc_auc_std']:.4f}")
    print(f"CV F1          : {winner_record['cv_f1_mean']:.4f}")
    print(f"CV Recall      : {winner_record['cv_recall_mean']:.4f}")
    print(f"CV Precision   : {winner_record['cv_precision_mean']:.4f}")
    print(f"CV Accuracy    : {winner_record['cv_accuracy_mean']:.4f}")
    print(f"Best Params    : {winner_record['best_params']}")

    # Step 4: Save artifacts (separate preprocessor + model per project layout, plus full candidates)
    fitted_preprocessor = winner_pipe.named_steps["preprocessor"]
    fitted_model = winner_pipe.named_steps["classifier"]
    feature_names_out = fitted_preprocessor.get_feature_names_out().tolist()

    joblib.dump(fitted_preprocessor, PREPROCESSOR_PATH)
    joblib.dump(fitted_model, MODEL_PATH)
    joblib.dump(fitted_candidates, ALL_CANDIDATES_PATH)

    metadata = {
        "selected_model_name": winner_name,
        "model_family": winner_record["family"],
        "class_weight": winner_record["class_weight"],
        "best_params": winner_record["best_params"],
        "selected_feature_set": selected_set,
        "numeric_features": selected_numeric,
        "categorical_features": list(CATEGORICAL_FEATURES),
        "input_features": selected_features,
        "engineered_features_retained": ablation_summary["retained_engineered_features"],
        "engineered_features_dropped": ablation_summary["dropped_engineered_features"],
        "transformed_feature_names": feature_names_out,
        "positive_label": POSITIVE_LABEL,
        "default_threshold": 0.50,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "sklearn_version": sklearn.__version__,
        "selection_criterion": "Highest 5-fold stratified CV ROC-AUC on X_train (tie-breaker: CV F1)",
        "cv_metrics": winner_record,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    training_summary = {
        "split": {
            "total_rows": int(len(X)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive": int(y_train.sum()),
            "test_positive": int(y_test.sum()),
            "train_churn_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100), 2),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
        },
        "feature_ablation": ablation_summary,
        "cv_results": cv_sorted,
        "selected_model_name": winner_name,
        "transformed_feature_count": len(feature_names_out),
    }
    TRAINING_SUMMARY_PATH.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")

    print(f"\n[Saved] Fitted preprocessor : {PREPROCESSOR_PATH}")
    print(f"[Saved] Fitted model        : {MODEL_PATH}")
    print(f"[Saved] All candidates      : {ALL_CANDIDATES_PATH}")
    print(f"[Saved] Model metadata      : {METADATA_PATH}")
    print(f"[Saved] Training summary    : {TRAINING_SUMMARY_PATH}")
    print("[OK] Phase 3 training pipeline completed successfully.")


if __name__ == "__main__":
    main()
