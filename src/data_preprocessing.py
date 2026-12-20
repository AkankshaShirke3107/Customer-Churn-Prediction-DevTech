"""Data loading, quality auditing, cleaning, feature engineering, and sklearn preprocessing.

Design goal (anti-leakage):
- Deterministic cleaning (row-level fixes that do not learn dataset statistics)
  runs in `clean_data()` and produces `data/processed/telco_churn_clean.csv`.
- Statistical preprocessing (imputation medians/modes, scaling, one-hot encoding)
  is defined as an *unfitted* `ColumnTransformer` in `build_preprocessor()` and
  must ONLY be fit on the training split inside `src/train.py`.

Run directly to execute Phase 1 inspection & cleaning:
    python -m src.data_preprocessing
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CLEAN_DATA_PATH,
    ENGINEERED_NUMERIC_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)

# Six internet-dependent add-on services used for `num_addon_services`
ADDON_SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the untouched raw CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Please place the CSV in data/raw/."
        )
    return pd.read_csv(path)


def _text_columns(df: pd.DataFrame) -> list[str]:
    """Return text/string columns safely on both pandas 2.x (object) and 3.x (str)."""
    return df.select_dtypes(include=["object", "string"]).columns.tolist()


def inspect_data_quality(df: pd.DataFrame, label: str = "RAW DATASET") -> dict[str, Any]:
    """Run comprehensive data quality checks and return a structured report."""
    print(f"\n{'=' * 70}")
    print(f"DATA QUALITY AUDIT — {label}")
    print(f"{'=' * 70}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\n--- Column Types ---")
    for col, dtype in df.dtypes.items():
        print(f"  {col:<22} {str(dtype):<10} unique={df[col].nunique(dropna=False)}")

    # Missing values (NaN)
    null_counts = df.isna().sum()
    null_cols = null_counts[null_counts > 0].to_dict()
    print(f"\nMissing (NaN) values: {null_cols if null_cols else 'None'}")

    # Hidden blank / whitespace-only strings in text columns
    blank_counts: dict[str, int] = {}
    for col in _text_columns(df):
        count = int(df[col].dropna().astype(str).str.strip().eq("").sum())
        if count > 0:
            blank_counts[col] = count
    print(f"Blank/whitespace strings: {blank_counts if blank_counts else 'None'}")

    # Duplicate rows and duplicate customer IDs
    exact_dupes = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {exact_dupes}")

    id_dupes = 0
    if ID_COLUMN in df.columns:
        id_dupes = int(df[ID_COLUMN].duplicated().sum())
        print(f"Duplicate {ID_COLUMN} values: {id_dupes}")

    # Target class distribution
    target_dist = {}
    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].value_counts(dropna=False)
        pcts = (counts / len(df) * 100).round(2)
        print(f"\n--- Target Distribution ({TARGET_COLUMN}) ---")
        for cls, cnt in counts.items():
            print(f"  {cls:<8}: {cnt:>5,} ({pcts[cls]:.2f}%)")
            target_dist[str(cls)] = {"count": int(cnt), "pct": float(pcts[cls])}

    # Inspect numeric summaries & IQR outlier counts
    outlier_summary: dict[str, Any] = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        print("\n--- Numeric Summary & IQR Outlier Check ---")
        for col in numeric_cols:
            series = df[col].dropna()
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((series < low) | (series > high)).sum())
            neg_count = int((series < 0).sum())
            outlier_summary[col] = {
                "min": float(series.min()),
                "median": float(series.median()),
                "max": float(series.max()),
                "negative_values": neg_count,
                "iqr_outliers": n_out,
            }
            print(
                f"  {col:<18} min={series.min():>8.2f}  med={series.median():>8.2f}  "
                f"max={series.max():>8.2f}  neg={neg_count}  iqr_outliers={n_out}"
            )

    # Check unique category values (spot typos or inconsistent labels)
    print("\n--- Categorical Unique Values ---")
    cat_cols = [c for c in _text_columns(df) if c != ID_COLUMN]
    for col in cat_cols:
        vals = sorted(df[col].dropna().astype(str).unique().tolist())
        if len(vals) <= 15:
            print(f"  {col:<20}: {vals}")
        else:
            print(f"  {col:<20}: {len(vals):,} unique values (sample: {vals[:5]} ...)")

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "null_counts": {k: int(v) for k, v in null_cols.items()},
        "blank_counts": blank_counts,
        "exact_duplicates": exact_dupes,
        "duplicate_ids": id_dupes,
        "target_distribution": target_dist,
        "numeric_summary": outlier_summary,
    }


def clean_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply documented, deterministic data cleaning steps.

    Returns:
        (cleaned_df, cleaning_log)
    """
    df = df_raw.copy()
    log: dict[str, Any] = {}

    # 1. Strip accidental leading/trailing whitespace from all text columns
    obj_cols = _text_columns(df)
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()

    # 2. Remove exact duplicate rows (and verify unique customerID)
    before_dupes = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["exact_duplicates_removed"] = int(before_dupes - len(df))

    if ID_COLUMN in df.columns:
        before_id = len(df)
        df = df.drop_duplicates(subset=[ID_COLUMN], keep="first").reset_index(drop=True)
        log["duplicate_ids_removed"] = int(before_id - len(df))

    # 3. Convert TotalCharges from text to float and inspect blank entries
    df["TotalCharges_raw_blank"] = df["TotalCharges"].eq("")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    nan_tc_mask = df["TotalCharges"].isna()
    nan_tc_count = int(nan_tc_mask.sum())
    log["total_charges_coerced_to_nan"] = nan_tc_count

    if nan_tc_count > 0:
        tenures_of_missing = df.loc[nan_tc_mask, "tenure"].value_counts().to_dict()
        log["missing_total_charges_tenure_values"] = {
            int(k): int(v) for k, v in tenures_of_missing.items()
        }
        print(
            f"\n[Cleaning] Found {nan_tc_count} blank/NaN TotalCharges rows. "
            f"Their tenure counts: {log['missing_total_charges_tenure_values']}"
        )
        # Domain-grounded decision:
        # Customers with tenure == 0 have just signed up and have not completed
        # their first billing cycle, so their cumulative TotalCharges is 0.0.
        # (Any hypothetical non-zero-tenure missing values would fall back to
        # MonthlyCharges * tenure rather than dropping valid records.)
        zero_tenure_missing = nan_tc_mask & (df["tenure"] == 0)
        df.loc[zero_tenure_missing, "TotalCharges"] = 0.0

        remaining_missing = df["TotalCharges"].isna()
        if remaining_missing.any():
            df.loc[remaining_missing, "TotalCharges"] = (
                df.loc[remaining_missing, "MonthlyCharges"]
                * df.loc[remaining_missing, "tenure"]
            )
        log["total_charges_filled_zero_for_tenure_0"] = int(zero_tenure_missing.sum())
        log["total_charges_filled_formula_other"] = int(remaining_missing.sum())

    df = df.drop(columns=["TotalCharges_raw_blank"])

    # 4. Validate numeric columns are non-negative and sensibly typed
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    for col in NUMERIC_FEATURES:
        if (df[col] < 0).any():
            raise ValueError(f"Invalid negative values detected in {col}.")

    # 5. Convert SeniorCitizen from 0/1 to readable Yes/No categorical labels
    #    (consistent with Partner, Dependents, PhoneService, PaperlessBilling).
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
        if df["SeniorCitizen"].isna().any():
            raise ValueError("Unexpected value in SeniorCitizen outside {0, 1}.")
        log["senior_citizen_mapped"] = "0 -> 'No', 1 -> 'Yes'"

    # Note on 'No internet service' / 'No phone service':
    # Kept intentionally as distinct categories because they differentiate
    # customers who do not have the base service from those who have it and
    # declined the add-on. This preserves signal without distorting segments.
    log["service_subcategories_policy"] = (
        "Preserved 'No internet service' and 'No phone service' as valid categories."
    )

    # 6. Validate target column contains only expected binary labels
    valid_targets = {"No", "Yes"}
    observed_targets = set(df[TARGET_COLUMN].unique())
    if not observed_targets.issubset(valid_targets):
        raise ValueError(
            f"Unexpected values in {TARGET_COLUMN}: {observed_targets - valid_targets}"
        )

    # 7. Drop identifier column so it can never leak into modeling.
    #    Note: After dropping customerID, some distinct customers on identical
    #    month-1 basic plans share identical feature profiles. They are KEPT
    #    intentionally because each corresponds to a unique customerID.
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
        log["dropped_columns"] = [ID_COLUMN]
    identical_profiles = int(df.duplicated().sum())
    log["distinct_customers_with_identical_profiles_kept"] = identical_profiles

    log["final_shape"] = [int(df.shape[0]), int(df.shape[1])]
    return df, log


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free, row-level engineered features.

    Safe to call identically on training, testing, and single-row inference data
    because no cross-row statistics are computed.
    """
    out = df.copy()

    # Count how many optional internet add-on services the customer subscribes to (0–6)
    out["num_addon_services"] = (
        out[ADDON_SERVICE_COLUMNS].eq("Yes").sum(axis=1).astype(int)
    )

    # Historical average monthly spend (avoids division by zero when tenure == 0)
    out["avg_monthly_spend"] = np.where(
        out["tenure"] > 0,
        out["TotalCharges"] / out["tenure"],
        out["MonthlyCharges"],
    ).round(2)

    return out


def encode_target(y: pd.Series) -> pd.Series:
    """Map string target ('No'/'Yes') to binary integer (0/1)."""
    mapped = y.map({"No": 0, POSITIVE_LABEL: 1})
    if mapped.isna().any():
        raise ValueError(f"Target contains unexpected values: {y[mapped.isna()].unique()}")
    return mapped.astype(int)


def build_preprocessor(include_engineered: bool = True) -> ColumnTransformer:
    """Build an *unfitted* ColumnTransformer for leak-free ML pipelines.

    Numeric columns: median imputation -> StandardScaler.
    Categorical columns: most-frequent imputation -> OneHotEncoder.
    """
    numeric_cols = list(NUMERIC_FEATURES)
    if include_engineered:
        numeric_cols.extend(ENGINEERED_NUMERIC_FEATURES)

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
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def save_clean_data(df: pd.DataFrame, path: Path = CLEAN_DATA_PATH) -> None:
    """Save the cleaned dataset to data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n[Saved] Cleaned dataset written to: {path}")


def main() -> None:
    """Run Phase 1 data audit, cleaning, verification, and save output."""
    df_raw = load_raw_data()
    raw_audit = inspect_data_quality(df_raw, label="RAW DATASET")

    df_clean, cleaning_log = clean_data(df_raw)
    print(f"\n{'=' * 70}")
    print("CLEANING DECISIONS LOG")
    print(f"{'=' * 70}")
    print(json.dumps(cleaning_log, indent=2))

    # Show specific rows that had blank TotalCharges in the raw file
    blank_rows = df_raw[df_raw["TotalCharges"].astype(str).str.strip().eq("")]
    if not blank_rows.empty:
        print("\n--- Rows with Blank TotalCharges in Raw Data (Sample) ---")
        print(
            blank_rows[
                ["customerID", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Churn"]
            ].to_string(index=False)
        )

    clean_audit = inspect_data_quality(df_clean, label="CLEANED DATASET")

    # Quick sanity check on engineered features (not persisted to CSV so raw EDA stays clean)
    df_eng_check = add_engineered_features(df_clean)
    assert df_eng_check["num_addon_services"].between(0, 6).all()
    assert not df_eng_check[ENGINEERED_NUMERIC_FEATURES].isna().any().any()

    save_clean_data(df_clean)

    # Assertions verifying data quality post-cleaning
    assert raw_audit["exact_duplicates"] == 0, "Raw data had unremoved exact duplicates!"
    assert raw_audit["duplicate_ids"] == 0, "Raw data had duplicate customer IDs!"
    assert clean_audit["null_counts"] == {}, "Cleaned data still has NaN values!"
    assert clean_audit["blank_counts"] == {}, "Cleaned data still has blank strings!"
    assert ID_COLUMN not in df_clean.columns, "ID column was not dropped!"

    # Save audit report for full reproducibility
    audit_path = CLEAN_DATA_PATH.parent.parent.parent / "reports" / "data_quality_summary.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(
            {
                "raw_audit": raw_audit,
                "cleaning_log": cleaning_log,
                "clean_audit": clean_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] Data quality report written to: {audit_path}")
    print("\n[OK] All Phase 1 data quality assertions passed.")


if __name__ == "__main__":
    main()
