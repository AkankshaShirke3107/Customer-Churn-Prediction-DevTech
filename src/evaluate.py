"""Comprehensive model evaluation, interpretation, fairness audit, and reporting.

Reads the trained artifacts saved by `src/train.py` and evaluates every
candidate model on the exact same untouched holdout test split.

Outputs:
- Figures in `reports/figures/`:
    09_feature_ablation.png
    10_model_comparison.png
    11_confusion_matrices.png
    12_roc_and_pr_curves.png
    13_feature_importance.png
    14_threshold_and_fairness.png
- `reports/metrics.json`          (machine-readable metrics for Streamlit)
- `reports/model_evaluation.txt`  (human-readable evaluation report)

Run:
    python -m src.evaluate
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable CLI figure export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import EVALUATION_REPORT_PATH, FIGURES_DIR, METRICS_PATH, MODELS_DIR, RANDOM_STATE
from src.train import (
    ALL_CANDIDATES_PATH,
    METADATA_PATH,
    TRAINING_SUMMARY_PATH,
    get_split,
    load_modeling_data,
)

# Consistent corporate theme matching Phase 2 EDA charts
COLOR_NAVY = "#1F3B5B"
COLOR_CORAL = "#D9534F"
COLOR_TEAL = "#2A9D8F"
COLOR_AMBER = "#E9A84C"
COLOR_SLATE = "#52606D"
FAMILY_COLORS = {
    "Logistic Regression": COLOR_NAVY,
    "Decision Tree": COLOR_AMBER,
    "Random Forest": COLOR_TEAL,
}


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", font_scale=0.98)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D9E2EC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    """Compute full classification metric bundle plus confusion matrix entries."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _clean_feature_label(name: str) -> str:
    """Turn sklearn ColumnTransformer feature names into readable labels."""
    return name.replace("num__", "").replace("cat__", "")


def plot_feature_ablation(ablation: dict[str, Any]) -> None:
    df_ab = pd.DataFrame(ablation["results"])
    order = ["base", "base_plus_addon", "base_plus_both"]
    labels = {
        "base": "Base\n(3 raw num + 16 cat)",
        "base_plus_addon": "Base +\nnum_addon_services",
        "base_plus_both": "Base + addon +\navg_monthly_spend",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    for ax, metric, title in [
        (axes[0], "cv_roc_auc_mean", "5-Fold CV ROC-AUC"),
        (axes[1], "cv_f1_mean", "5-Fold CV F1-Score"),
    ]:
        x = np.arange(len(order))
        w = 0.34
        for idx, (model_key, color) in enumerate(
            [("LogisticRegression", COLOR_NAVY), ("RandomForest", COLOR_TEAL)]
        ):
            vals = [
                df_ab.loc[
                    (df_ab["feature_set"] == s) & (df_ab["model"] == model_key), metric
                ].values[0]
                for s in order
            ]
            bars = ax.bar(x + (idx - 0.5) * w, vals, width=w, color=color, label=model_key, edgecolor="white")
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.002,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    color="#243B53",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([labels[s] for s in order], fontsize=9)
        y_min = max(0.0, df_ab[metric].min() - 0.03)
        y_max = min(1.0, df_ab[metric].max() + 0.025)
        ax.set_ylim(y_min, y_max)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel(title)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"Feature Set Ablation Study (Selected: {ablation['selected_feature_set']})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_feature_ablation.png")
    plt.close(fig)


def plot_model_comparison(eval_rows: list[dict[str, Any]], winner_name: str) -> None:
    df_ev = pd.DataFrame(eval_rows)
    short_names = [n.replace("Logistic Regression", "LogReg").replace("Decision Tree", "DecTree").replace("Random Forest", "RandForest") for n in df_ev["model_name"]]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Key test metrics comparison
    metrics = ["roc_auc", "f1", "recall", "precision", "accuracy"]
    metric_labels = ["ROC-AUC", "F1", "Recall", "Precision", "Accuracy"]
    palette = [COLOR_TEAL, COLOR_CORAL, COLOR_AMBER, "#486581", "#9FB3C8"]
    x = np.arange(len(df_ev))
    w = 0.16

    for i, (m, ml, c) in enumerate(zip(metrics, metric_labels, palette)):
        vals = [r["test"][m] for r in eval_rows]
        axes[0].bar(x + (i - 2) * w, vals, width=w, color=c, label=ml, edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.8)
    axes[0].set_ylim(0.35, 0.92)
    axes[0].set_ylabel("Score (Holdout Test Set)")
    axes[0].set_title("Test Set Performance Across All 6 Candidate Models", fontsize=11.5, fontweight="bold")
    axes[0].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    # Right: Train vs Test ROC-AUC (overfitting audit)
    y_pos = np.arange(len(df_ev))
    train_aucs = [r["train"]["roc_auc"] for r in eval_rows]
    test_aucs = [r["test"]["roc_auc"] for r in eval_rows]
    gaps = [round(tr - te, 4) for tr, te in zip(train_aucs, test_aucs)]

    axes[1].barh(y_pos + 0.18, train_aucs, height=0.34, color="#9FB3C8", label="Train ROC-AUC")
    axes[1].barh(y_pos - 0.18, test_aucs, height=0.34, color=COLOR_NAVY, label="Test ROC-AUC")
    for idx, (tr, te, gap) in enumerate(zip(train_aucs, test_aucs, gaps)):
        axes[1].text(max(tr, te) + 0.004, idx, f"gap {gap:+.3f}", va="center", fontsize=8.2, color="#243B53")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(short_names, fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.70, 1.00)
    axes[1].set_xlabel("ROC-AUC")
    axes[1].set_title("Overfitting Audit: Train vs. Test ROC-AUC", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.suptitle(f"Model Comparison & Overfitting Check (Winner: {winner_name})", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_model_comparison.png")
    plt.close(fig)


def plot_confusion_matrices(
    best_per_family: dict[str, dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    for ax, (family, row) in zip(axes, best_per_family.items()):
        cm = row["test"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        total = mat.sum()
        labels = np.array(
            [
                [f"TN\n{cm['tn']:,}\n({cm['tn']/total*100:.1f}%)", f"FP\n{cm['fp']:,}\n({cm['fp']/total*100:.1f}%)"],
                [f"FN\n{cm['fn']:,}\n({cm['fn']/total*100:.1f}%)", f"TP\n{cm['tp']:,}\n({cm['tp']/total*100:.1f}%)"],
            ]
        )
        sns.heatmap(
            mat,
            ax=ax,
            annot=labels,
            fmt="",
            cmap="Blues",
            cbar=False,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"fontsize": 10.5, "fontweight": "bold"},
            xticklabels=["Pred: No", "Pred: Yes"],
            yticklabels=["Actual: No", "Actual: Yes"],
        )
        ax.set_title(
            f"{row['model_name']}\n(Rec={row['test']['recall']:.3f}, Prec={row['test']['precision']:.3f}, F1={row['test']['f1']:.3f})",
            fontsize=10.2,
            fontweight="bold",
            pad=10,
        )

    fig.suptitle("Holdout Test Set Confusion Matrices — Best Model per Family (threshold = 0.50)", fontsize=13, fontweight="bold", y=1.05)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "11_confusion_matrices.png")
    plt.close(fig)


def plot_roc_and_pr_curves(
    best_per_family: dict[str, dict[str, Any]],
    proba_map: dict[str, np.ndarray],
    y_test: pd.Series,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    prevalence = float(y_test.mean())

    for family, row in best_per_family.items():
        name = row["model_name"]
        probs = proba_map[name]
        color = FAMILY_COLORS[family]

        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, color=color, linewidth=2.2, label=f"{name} (AUC={row['test']['roc_auc']:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[1].plot(rec, prec, color=color, linewidth=2.2, label=f"{name} (PR-AUC={row['test']['pr_auc']:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#9FB3C8", linewidth=1.4, label="Random (AUC=0.500)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curves (Holdout Test Set)", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.4)

    axes[1].axhline(prevalence, linestyle="--", color="#9FB3C8", linewidth=1.4, label=f"Baseline ({prevalence:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves (Holdout Test Set)", fontsize=12, fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=8.4)

    fig.suptitle("Discrimination Curves — Best Model per Family", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "12_roc_and_pr_curves.png")
    plt.close(fig)


def plot_feature_importance(
    perm_df: pd.DataFrame,
    native_df: pd.DataFrame,
    winner_name: str,
    native_title: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.0))

    top_perm = perm_df.head(15).sort_values("importance_mean", ascending=True)
    axes[0].barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color=COLOR_NAVY,
        alpha=0.9,
        capsize=3,
        edgecolor="white",
    )
    axes[0].set_xlabel("Mean Drop in Test ROC-AUC When Permuted")
    axes[0].set_title(f"Top 15 Raw Input Features\n(Permutation Importance — {winner_name})", fontsize=11, fontweight="bold")

    top_nat = native_df.head(15).copy()
    if "signed" in top_nat.columns and top_nat["signed"].any():
        top_nat = top_nat.sort_values("value", ascending=True)
        colors = [COLOR_CORAL if v > 0 else COLOR_TEAL for v in top_nat["value"]]
        axes[1].barh(top_nat["feature"], top_nat["value"], color=colors, edgecolor="white")
        axes[1].axvline(0, color="#52606D", linewidth=1.1)
        axes[1].set_xlabel("Standardized Coefficient (red = higher churn risk)")
    else:
        top_nat = top_nat.sort_values("value", ascending=True)
        axes[1].barh(top_nat["feature"], top_nat["value"], color=COLOR_TEAL, edgecolor="white")
        axes[1].set_xlabel("Importance Score")
    axes[1].set_title(native_title, fontsize=11, fontweight="bold")

    fig.suptitle("Model Interpretation & Key Churn Drivers", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "13_feature_importance.png")
    plt.close(fig)


def plot_threshold_and_fairness(
    thresh_df: pd.DataFrame,
    fairness_rows: list[dict[str, Any]],
    winner_name: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.1))

    # Left: Threshold trade-off curve
    axes[0].plot(thresh_df["threshold"], thresh_df["precision"], marker="o", color=COLOR_NAVY, linewidth=2.1, label="Precision")
    axes[0].plot(thresh_df["threshold"], thresh_df["recall"], marker="s", color=COLOR_CORAL, linewidth=2.1, label="Recall")
    axes[0].plot(thresh_df["threshold"], thresh_df["f1"], marker="^", color=COLOR_TEAL, linewidth=2.1, label="F1-Score")
    axes[0].axvline(0.50, linestyle="--", color=COLOR_AMBER, linewidth=1.5, label="Default (0.50)")
    axes[0].set_xlabel("Classification Probability Threshold")
    axes[0].set_ylabel("Score (Test Set)")
    axes[0].set_ylim(0.25, 0.95)
    axes[0].set_title(f"Threshold Trade-Off ({winner_name})", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8.8)

    # Right: Demographic Fairness Recall vs FPR
    demo_df = pd.DataFrame([r for r in fairness_rows if r["attribute"] in {"gender", "SeniorCitizen", "Partner", "Dependents"}])
    demo_labels = [f"{r.attribute}: {r.group}\n(n={r.n})" for r in demo_df.itertuples()]
    y_pos = np.arange(len(demo_df))

    axes[1].barh(y_pos + 0.18, demo_df["recall"], height=0.34, color=COLOR_CORAL, label="Recall (TPR)")
    axes[1].barh(y_pos - 0.18, demo_df["fpr"], height=0.34, color=COLOR_NAVY, label="False Positive Rate (FPR)")
    for idx, r in enumerate(demo_df.itertuples()):
        axes[1].text(r.recall + 0.015, idx + 0.18, f"{r.recall:.2f}", va="center", fontsize=8.2)
        axes[1].text(r.fpr + 0.015, idx - 0.18, f"{r.fpr:.2f}", va="center", fontsize=8.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(demo_labels, fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Rate (Holdout Test Set)")
    axes[1].set_title("Demographic Error-Rate Check (Recall vs. FPR)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Decision Threshold Analysis & Demographic Fairness Audit", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "14_threshold_and_fairness.png")
    plt.close(fig)


def main() -> None:
    setup_plot_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load saved metadata, training summary, and fitted candidate pipelines
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    training_summary = json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
    candidates = joblib.load(ALL_CANDIDATES_PATH)

    X, y = load_modeling_data()
    X_train, X_test, y_train, y_test = get_split(X, y)

    # Verify exact split consistency with src/train.py
    assert len(X_train) == training_summary["split"]["train_rows"]
    assert len(X_test) == training_summary["split"]["test_rows"]
    assert int(y_test.sum()) == training_summary["split"]["test_positive"]

    selected_features = metadata["input_features"]
    winner_name = metadata["selected_model_name"]
    cv_lookup = {r["model_name"]: r for r in training_summary["cv_results"]}

    print("=" * 72)
    print("HOLDOUT TEST SET EVALUATION (ALL 6 CANDIDATE MODELS)")
    print("=" * 72)

    eval_rows: list[dict[str, Any]] = []
    proba_map: dict[str, np.ndarray] = {}
    for name, pipe in candidates.items():
        tr_proba = pipe.predict_proba(X_train[selected_features])[:, 1]
        tr_pred = (tr_proba >= 0.50).astype(int)
        te_proba = pipe.predict_proba(X_test[selected_features])[:, 1]
        te_pred = (te_proba >= 0.50).astype(int)

        tr_m = compute_metrics(y_train, tr_pred, tr_proba)
        te_m = compute_metrics(y_test, te_pred, te_proba)
        proba_map[name] = te_proba

        row = {
            "model_name": name,
            "family": name.split(" (")[0],
            "class_weight": "balanced" if "(Balanced)" in name else "default",
            "best_params": cv_lookup[name]["best_params"],
            "cv": {
                "roc_auc_mean": cv_lookup[name]["cv_roc_auc_mean"],
                "roc_auc_std": cv_lookup[name]["cv_roc_auc_std"],
                "f1_mean": cv_lookup[name]["cv_f1_mean"],
                "recall_mean": cv_lookup[name]["cv_recall_mean"],
                "precision_mean": cv_lookup[name]["cv_precision_mean"],
                "accuracy_mean": cv_lookup[name]["cv_accuracy_mean"],
            },
            "train": tr_m,
            "test": te_m,
            "overfitting_gap": {
                "roc_auc": round(tr_m["roc_auc"] - te_m["roc_auc"], 4),
                "f1": round(tr_m["f1"] - te_m["f1"], 4),
                "accuracy": round(tr_m["accuracy"] - te_m["accuracy"], 4),
            },
        }
        eval_rows.append(row)
        print(
            f"  {name:<32} | Test AUC={te_m['roc_auc']:.4f} | F1={te_m['f1']:.4f} "
            f"| Rec={te_m['recall']:.4f} | Prec={te_m['precision']:.4f} | Acc={te_m['accuracy']:.4f} "
            f"| AUC gap={row['overfitting_gap']['roc_auc']:+.4f}"
        )

    # Best model per family (by CV ROC-AUC — avoids peeking at test set!)
    best_per_family: dict[str, dict[str, Any]] = {}
    for family in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        fam_rows = [r for r in eval_rows if r["family"] == family]
        best_per_family[family] = max(fam_rows, key=lambda r: (r["cv"]["roc_auc_mean"], r["cv"]["f1_mean"]))

    winner_pipe = candidates[winner_name]
    winner_row = next(r for r in eval_rows if r["model_name"] == winner_name)
    winner_proba = proba_map[winner_name]

    # Threshold trade-off analysis on the winning model (diagnostic view)
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    thresh_records = []
    for t in thresholds:
        preds = (winner_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        thresh_records.append(
            {
                "threshold": t,
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "tn": int(tn),
                "flagged_customers": int(preds.sum()),
                "flagged_pct": round(float(preds.mean() * 100), 2),
            }
        )
    thresh_df = pd.DataFrame(thresh_records)

    # Permutation importance on raw input features (model-agnostic!)
    print("\nComputing permutation importance on holdout test set...")
    perm = permutation_importance(
        winner_pipe,
        X_test[selected_features],
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": selected_features,
            "importance_mean": perm.importances_mean.round(5),
            "importance_std": perm.importances_std.round(5),
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    # Native model interpretability (coefficients for LogReg; impurity importance for tree/RF)
    clf = winner_pipe.named_steps["classifier"]
    prep = winner_pipe.named_steps["preprocessor"]
    feat_names = [_clean_feature_label(f) for f in prep.get_feature_names_out()]

    if hasattr(clf, "coef_"):
        coefs = clf.coef_.ravel()
        native_df = pd.DataFrame(
            {
                "feature": feat_names,
                "value": coefs.round(4),
                "abs_value": np.abs(coefs).round(4),
                "odds_ratio": np.exp(coefs).round(4),
                "signed": True,
            }
        ).sort_values("abs_value", ascending=False).reset_index(drop=True)
        native_title = f"Top 15 Encoded Feature Coefficients\n(Log-Odds — {winner_name})"
    else:
        imps = clf.feature_importances_
        native_df = pd.DataFrame(
            {
                "feature": feat_names,
                "value": imps.round(5),
                "abs_value": imps.round(5),
                "signed": False,
            }
        ).sort_values("abs_value", ascending=False).reset_index(drop=True)
        native_title = f"Top 15 Encoded Feature Importances\n(Impurity — {winner_name})"

    # Segment & demographic fairness analysis on holdout test set (threshold=0.50)
    winner_pred = (winner_proba >= 0.50).astype(int)
    audit_attrs = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "Contract",
        "InternetService",
        "PaymentMethod",
    ]
    fairness_rows = []
    for attr in audit_attrs:
        for grp in sorted(X_test[attr].unique().tolist()):
            mask = (X_test[attr] == grp).values
            yt_g = y_test.values[mask]
            yp_g = winner_pred[mask]
            pr_g = winner_proba[mask]
            tn, fp, fn, tp = confusion_matrix(yt_g, yp_g, labels=[0, 1]).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            auc_val = (
                round(float(roc_auc_score(yt_g, pr_g)), 4)
                if len(np.unique(yt_g)) == 2
                else None
            )
            fairness_rows.append(
                {
                    "attribute": attr,
                    "group": str(grp),
                    "n": int(mask.sum()),
                    "actual_churn_pct": round(float(yt_g.mean() * 100), 2),
                    "pred_churn_pct": round(float(yp_g.mean() * 100), 2),
                    "recall": round(float(recall_score(yt_g, yp_g, zero_division=0)), 4),
                    "precision": round(float(precision_score(yt_g, yp_g, zero_division=0)), 4),
                    "fpr": round(float(fpr), 4),
                    "roc_auc": auc_val,
                }
            )

    # Save all 6 Phase 3 figures
    plot_feature_ablation(training_summary["feature_ablation"])
    plot_model_comparison(eval_rows, winner_name)
    plot_confusion_matrices(best_per_family)
    plot_roc_and_pr_curves(best_per_family, proba_map, y_test)
    plot_feature_importance(perm_df, native_df, winner_name, native_title)
    plot_threshold_and_fairness(thresh_df, fairness_rows, winner_name)

    # Write machine-readable metrics.json for Phase 4 Streamlit dashboard
    metrics_payload = {
        "split": training_summary["split"],
        "selected_model_name": winner_name,
        "selection_criterion": metadata["selection_criterion"],
        "feature_ablation": training_summary["feature_ablation"],
        "models": eval_rows,
        "best_per_family": {k: v["model_name"] for k, v in best_per_family.items()},
        "threshold_analysis": thresh_records,
        "permutation_importance": perm_df.to_dict(orient="records"),
        "native_feature_importance": native_df.head(25).to_dict(orient="records"),
        "fairness_and_segment_audit": fairness_rows,
        "naive_majority_baseline": {
            "test_accuracy": round(float(1.0 - y_test.mean()), 4),
            "test_recall": 0.0,
            "test_precision": 0.0,
            "test_f1": 0.0,
            "test_roc_auc": 0.5,
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Write human-readable reports/model_evaluation.txt
    cm = winner_row["test"]["confusion_matrix"]
    lines = [
        "=" * 78,
        "MODEL EVALUATION REPORT — TELCO CUSTOMER CHURN PREDICTION SYSTEM",
        "=" * 78,
        f"Dataset split : {training_summary['split']['train_rows']:,} train / "
        f"{training_summary['split']['test_rows']:,} test (stratified 80/20, seed={RANDOM_STATE})",
        f"Positive class: Churn = 'Yes' (1) — customer discontinued service",
        f"Test churn    : {training_summary['split']['test_positive']:,} / "
        f"{training_summary['split']['test_rows']:,} ({training_summary['split']['test_churn_rate_pct']:.2f}%)",
        f"Naive baseline: Always predict 'No' -> Accuracy={1.0 - y_test.mean():.4f}, Recall=0.0000, ROC-AUC=0.5000",
        "",
        "-" * 78,
        "1. FEATURE ABLATION STUDY (5-FOLD STRATIFIED CV ON TRAINING SET ONLY)",
        "-" * 78,
        f"Train corr(MonthlyCharges, avg_monthly_spend) = "
        f"{training_summary['feature_ablation']['train_corr_monthly_vs_avg_spend']:.6f}",
        f"Selected feature set: {training_summary['feature_ablation']['selected_feature_set']}",
        f"Retained engineered : {training_summary['feature_ablation']['retained_engineered_features']}",
        f"Dropped engineered  : {training_summary['feature_ablation']['dropped_engineered_features']}",
        f"Decision rationale  : {training_summary['feature_ablation']['rationale']}",
        "",
    ]
    for r in training_summary["feature_ablation"]["results"]:
        lines.append(
            f"  {r['feature_set']:<16} | {r['model']:<18} | "
            f"CV AUC={r['cv_roc_auc_mean']:.4f} +/- {r['cv_roc_auc_std']:.4f} | "
            f"CV F1={r['cv_f1_mean']:.4f} | CV Rec={r['cv_recall_mean']:.4f}"
        )

    lines.extend(
        [
            "",
            "-" * 78,
            "2. MODEL COMPARISON (CV ON TRAIN + UNTOUCHED HOLDOUT TEST SET, THRESHOLD=0.50)",
            "-" * 78,
            f"{'Model':<31} {'CV AUC':>7} {'TestAUC':>8} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC Gap':>8}",
        ]
    )
    for r in eval_rows:
        lines.append(
            f"{r['model_name']:<31} "
            f"{r['cv']['roc_auc_mean']:>7.4f} "
            f"{r['test']['roc_auc']:>8.4f} "
            f"{r['test']['accuracy']:>6.4f} "
            f"{r['test']['precision']:>6.4f} "
            f"{r['test']['recall']:>6.4f} "
            f"{r['test']['f1']:>6.4f} "
            f"{r['overfitting_gap']['roc_auc']:>+8.4f}"
        )

    lines.extend(
        [
            "",
            "-" * 78,
            f"3. SELECTED FINAL MODEL: {winner_name}",
            "-" * 78,
            f"Selection rule : {metadata['selection_criterion']}",
            f"Best params    : {winner_row['best_params']}",
            f"Test metrics   : Accuracy={winner_row['test']['accuracy']:.4f} | "
            f"Precision={winner_row['test']['precision']:.4f} | "
            f"Recall={winner_row['test']['recall']:.4f} | "
            f"F1={winner_row['test']['f1']:.4f} | "
            f"ROC-AUC={winner_row['test']['roc_auc']:.4f} | "
            f"PR-AUC={winner_row['test']['pr_auc']:.4f}",
            f"Overfitting gap: ROC-AUC {winner_row['overfitting_gap']['roc_auc']:+.4f} | "
            f"F1 {winner_row['overfitting_gap']['f1']:+.4f} | "
            f"Accuracy {winner_row['overfitting_gap']['accuracy']:+.4f}",
            "",
            "Confusion Matrix (Holdout Test Set, n=1,409):",
            f"                    Pred: No     Pred: Yes",
            f"  Actual: No   ->  TN={cm['tn']:>5}      FP={cm['fp']:>5}",
            f"  Actual: Yes  ->  FN={cm['fn']:>5}      TP={cm['tp']:>5}",
            "",
            "Business Meaning of Errors:",
            f"  - False Positives (FP={cm['fp']}): Predicted to churn, but would actually stay.",
            "    Cost: Wasted retention incentive / outreach effort, though minor customer friction.",
            f"  - False Negatives (FN={cm['fn']}): Actually churned, but missed by the model.",
            "    Cost: Lost recurring subscription revenue + higher replacement acquisition cost.",
            "    In telecom retention, missing a true churner (FN) is usually MORE costly than",
            "    a modest outreach to a loyal customer (FP), which is why evaluating Recall, F1,",
            "    and decision thresholds matters alongside ROC-AUC.",
            "",
            "-" * 78,
            "4. DECISION THRESHOLD TRADE-OFF (DIAGNOSTIC — SELECTED MODEL)",
            "-" * 78,
            f"{'Thresh':>6} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7} {'FP':>5} {'FN':>5} {'Flagged%':>9}",
        ]
    )
    for t in thresh_records:
        lines.append(
            f"{t['threshold']:>6.2f} {t['precision']:>7.4f} {t['recall']:>7.4f} "
            f"{t['f1']:>7.4f} {t['accuracy']:>7.4f} {t['fp']:>5} {t['fn']:>5} {t['flagged_pct']:>8.1f}%"
        )

    lines.extend(
        [
            "",
            "-" * 78,
            "5. TOP 10 FEATURES (PERMUTATION IMPORTANCE ON TEST ROC-AUC)",
            "-" * 78,
        ]
    )
    for i, r in enumerate(perm_df.head(10).itertuples(), start=1):
        lines.append(f"  {i:>2}. {r.feature:<22} mean_drop={r.importance_mean:+.5f} (+/- {r.importance_std:.5f})")

    lines.extend(
        [
            "",
            "-" * 78,
            "6. FAIRNESS & SEGMENT ERROR-RATE SUMMARY (TEST SET, THRESHOLD=0.50)",
            "-" * 78,
            f"{'Attribute':<16} {'Group':<26} {'n':>4} {'Churn%':>7} {'Rec':>6} {'Prec':>6} {'FPR':>6} {'AUC':>7}",
        ]
    )
    for r in fairness_rows:
        auc_s = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "   N/A"
        lines.append(
            f"{r['attribute']:<16} {r['group']:<26} {r['n']:>4} "
            f"{r['actual_churn_pct']:>6.1f}% {r['recall']:>6.3f} {r['precision']:>6.3f} "
            f"{r['fpr']:>6.3f} {auc_s:>7}"
        )

    lines.extend(
        [
            "",
            "-" * 78,
            "7. LIMITATIONS & CONSTRAINTS",
            "-" * 78,
            "  - Fictional sample dataset (7,043 records): no timestamp/cohort date, so",
            "    random stratified split cannot test temporal drift over future months.",
            "  - Missing unobserved drivers: customer complaints, outage history, competitor",
            "    offers, promotional discounts, and household income are not available.",
            "  - Correlation != causation: feature importance reflects predictive signal,",
            "    not proven causal levers. Retention actions require A/B testing & human review.",
            "  - Demographic disparity: groups with higher base churn (e.g., SeniorCitizen=Yes)",
            "    experience higher Recall & higher FPR at a fixed threshold. Monitor fairness",
            "    if outreach carries negative side effects (e.g., annoying messages).",
            "=" * 78,
        ]
    )

    EVALUATION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[Saved] Metrics JSON     : {METRICS_PATH}")
    print(f"[Saved] Evaluation report: {EVALUATION_REPORT_PATH}")
    print("[Saved] 6 evaluation figures (09-14) in reports/figures/")
    print("[OK] Phase 3 evaluation completed successfully.")


if __name__ == "__main__":
    main()
