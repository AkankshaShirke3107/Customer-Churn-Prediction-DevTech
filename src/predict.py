"""Validated churn inference and local factor explanation module.

Loads the fitted preprocessor, winning classifier, and metadata saved by
`src/train.py`. Used directly by `app.py` and can also be imported in scripts
or notebooks.

Key design points:
- Validates required fields, data types, allowed categorical values, finite
  numeric ranges, and logical service dependencies (e.g., if `InternetService`
  is `'No'`, internet add-ons must be `'No internet service'`).
- Computes local, customer-specific feature impact estimates using
  one-at-a-time sensitivity (replacing each feature with a stable reference
  value and measuring the real change in `predict_proba`).
- Clearly flags all outputs as probabilistic estimates, not guarantees.

Quick CLI test:
    python -m src.predict
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, MODEL_PATH, PREPROCESSOR_PATH

METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Strict allowed values matching the cleaned training dataset categories
ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Valid numeric bounds (generous enough for realistic future customers, blocks invalid data)
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "tenure": (0.0, 120.0),
    "MonthlyCharges": (0.0, 500.0),
    "TotalCharges": (0.0, 20000.0),
}

# Stable lower-risk / typical baseline profile used ONLY for local sensitivity explanations
# (shows "how changing this single feature shifts this customer's predicted probability")
REFERENCE_PROFILE: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 36,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 65.0,
    "TotalCharges": 2340.0,
}

# Human-friendly labels for UI display
FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "SeniorCitizen": "Senior Citizen",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "Contract": "Contract Type",
    "gender": "Gender",
    "Partner": "Partner",
    "Dependents": "Dependents",
}


class ArtifactError(RuntimeError):
    """Raised when required model or preprocessing artifacts are missing or corrupt."""


@dataclass
class LoadedArtifacts:
    preprocessor: Any
    model: Any
    metadata: dict[str, Any]


def load_artifacts(
    preprocessor_path: Path = PREPROCESSOR_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> LoadedArtifacts:
    """Load saved preprocessor, trained classifier, and metadata JSON."""
    missing = [
        str(p) for p in (preprocessor_path, model_path, metadata_path) if not p.exists()
    ]
    if missing:
        raise ArtifactError(
            "Missing required model artifacts:\n- "
            + "\n- ".join(missing)
            + "\nPlease run `python -m src.train` first."
        )
    try:
        preprocessor = joblib.load(preprocessor_path)
        model = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactError(f"Failed to load saved model artifacts: {exc}") from exc

    required_keys = {"input_features", "selected_model_name", "default_threshold"}
    if not required_keys.issubset(metadata.keys()):
        raise ArtifactError(
            f"Model metadata is missing expected keys: {required_keys - set(metadata.keys())}"
        )

    return LoadedArtifacts(preprocessor=preprocessor, model=model, metadata=metadata)


def validate_customer_input(
    raw_input: dict[str, Any], required_features: list[str]
) -> tuple[dict[str, Any], list[str]]:
    """Validate and coerce a single customer record.

    Returns:
        (cleaned_record, non_blocking_warnings)

    Raises:
        ValueError: if any field is missing, invalid, non-finite, or out of range.
    """
    if not isinstance(raw_input, dict):
        raise ValueError("Customer input must be provided as a dictionary.")

    missing = [f for f in required_features if f not in raw_input or raw_input[f] is None]
    if missing:
        raise ValueError(f"Missing required customer fields: {', '.join(missing)}")

    cleaned: dict[str, Any] = {}
    warnings: list[str] = []

    for feat in required_features:
        val = raw_input[feat]
        if feat in NUMERIC_BOUNDS:
            if isinstance(val, bool):
                raise ValueError(f"Field '{feat}' must be a number, not a boolean.")
            try:
                num = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Field '{feat}' must be numeric; got {val!r}.") from exc
            if not math.isfinite(num):
                raise ValueError(f"Field '{feat}' must be a finite number; got {val!r}.")
            low, high = NUMERIC_BOUNDS[feat]
            if num < low or num > high:
                raise ValueError(
                    f"Field '{feat}' must be between {low:.0f} and {high:,.0f}; got {num:.2f}."
                )
            cleaned[feat] = int(round(num)) if feat == "tenure" else round(num, 2)
        elif feat in ALLOWED_CATEGORIES:
            text = str(val).strip()
            allowed = ALLOWED_CATEGORIES[feat]
            if text not in allowed:
                raise ValueError(
                    f"Invalid value {val!r} for '{feat}'. Allowed values: {allowed}"
                )
            cleaned[feat] = text
        else:
            cleaned[feat] = val

    # Logical consistency checks (block impossible combinations, warn on unusual ones)
    if cleaned.get("PhoneService") == "No" and cleaned.get("MultipleLines") != "No phone service":
        raise ValueError(
            "Logical mismatch: when PhoneService is 'No', MultipleLines must be 'No phone service'."
        )
    if cleaned.get("PhoneService") == "Yes" and cleaned.get("MultipleLines") == "No phone service":
        raise ValueError(
            "Logical mismatch: when PhoneService is 'Yes', MultipleLines cannot be 'No phone service'."
        )

    if cleaned.get("InternetService") == "No":
        bad_addons = [
            c for c in INTERNET_ADDON_COLS if cleaned.get(c) != "No internet service"
        ]
        if bad_addons:
            raise ValueError(
                "Logical mismatch: when InternetService is 'No', add-ons "
                f"({', '.join(bad_addons)}) must be 'No internet service'."
            )
    else:
        bad_addons = [
            c for c in INTERNET_ADDON_COLS if cleaned.get(c) == "No internet service"
        ]
        if bad_addons:
            raise ValueError(
                "Logical mismatch: when customer has internet service, add-ons "
                f"({', '.join(bad_addons)}) cannot be 'No internet service'."
            )

    # Helpful non-blocking warnings for unusual billing combinations
    tenure = cleaned.get("tenure", 0)
    monthly = cleaned.get("MonthlyCharges", 0.0)
    total = cleaned.get("TotalCharges", 0.0)

    if tenure == 0 and total > 0:
        warnings.append(
            "Tenure is 0 months, but Total Charges is above $0. "
            "New customers normally have Total Charges = $0 until the first bill."
        )
    if tenure > 0 and monthly > 0 and total < monthly * 0.5:
        warnings.append(
            f"Total Charges (${total:,.2f}) is lower than expected for {tenure} months "
            f"at ${monthly:,.2f}/month. Double-check billing values."
        )
    if tenure > 0 and monthly > 0 and total > tenure * monthly * 1.5 + 100:
        warnings.append(
            f"Total Charges (${total:,.2f}) is noticeably higher than "
            f"tenure × Monthly Charges (${tenure * monthly:,.2f}). Check if a plan changed recently."
        )

    return cleaned, warnings


def classify_risk_tier(probability: float) -> str:
    """Map churn probability (0–1) to a simple business risk tier."""
    if probability >= 0.65:
        return "High Risk"
    if probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def explain_single_prediction(
    cleaned_input: dict[str, Any],
    base_prob: float,
    artifacts: LoadedArtifacts,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Estimate single-feature impact on this customer's churn probability.

    Uses one-at-a-time counterfactual replacement against REFERENCE_PROFILE
    (plus keeping logical Phone/Internet dependencies valid). Positive delta_pp
    means the customer's current attribute value pushed predicted risk UP
    relative to the comparison value.
    """
    features = artifacts.metadata["input_features"]
    perturbation_rows: list[pd.DataFrame] = []
    meta_rows: list[tuple[str, Any, Any]] = []

    for feat in features:
        if feat == "gender":
            continue  # Skip gender in retention-driver list so outreach focuses on actionable factors

        # Skip add-ons when customer has no base internet/phone service
        if feat in INTERNET_ADDON_COLS and cleaned_input["InternetService"] == "No":
            continue
        if feat == "MultipleLines" and cleaned_input["PhoneService"] == "No":
            continue

        ref_val = REFERENCE_PROFILE[feat]
        cur_val = cleaned_input[feat]

        # Skip unchanged values
        if cur_val == ref_val:
            continue

        modified = dict(cleaned_input)
        modified[feat] = ref_val

        # Keep coupled features logically coherent during sensitivity substitution
        if feat == "InternetService" and ref_val != "No" and cleaned_input["InternetService"] == "No":
            for c in INTERNET_ADDON_COLS:
                modified[c] = "No"
        elif feat == "tenure":
            # Adjust TotalCharges proportionally so we don't construct an impossible (tenure=36, Total=$20) row
            modified["TotalCharges"] = round(cleaned_input["MonthlyCharges"] * float(ref_val), 2)
        elif feat == "TotalCharges":
            # Evaluate TotalCharges only when different from tenure * monthly baseline
            continue

        perturbation_rows.append(pd.DataFrame([modified])[features])
        meta_rows.append((feat, cur_val, ref_val))

    if not perturbation_rows:
        return []

    batch_df = pd.concat(perturbation_rows, ignore_index=True)
    transformed = artifacts.preprocessor.transform(batch_df)
    ref_probs = artifacts.model.predict_proba(transformed)[:, 1]

    explanations: list[dict[str, Any]] = []
    for (feat, cur_val, ref_val), ref_prob in zip(meta_rows, ref_probs):
        delta_pp = (base_prob - float(ref_prob)) * 100.0
        if abs(delta_pp) < 0.2:
            continue
        explanations.append(
            {
                "feature": feat,
                "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "current_value": cur_val,
                "reference_value": ref_val,
                "delta_pp": round(delta_pp, 2),
                "direction": "Increases risk" if delta_pp > 0 else "Reduces risk",
            }
        )

    explanations.sort(key=lambda d: abs(d["delta_pp"]), reverse=True)
    return explanations[:top_n]


def build_tailored_recommendations(
    cleaned_input: dict[str, Any], risk_tier: str
) -> list[str]:
    """Generate practical retention talking points matched to the customer's profile."""
    tips: list[str] = []

    if risk_tier == "Low Risk":
        tips.append(
            "No urgent retention discount needed — maintain service quality and consider a light check-in or loyalty appreciation message."
        )
        return tips

    if cleaned_input["Contract"] == "Month-to-month":
        tips.append(
            "Offer a transparent incentive to move to a 1-year contract (e.g., modest monthly discount or fee waiver) after reviewing account history."
        )
    if cleaned_input["tenure"] <= 12:
        tips.append(
            "Prioritize proactive onboarding check-in (setup satisfaction, billing clarity, and first-year milestone support)."
        )
    if cleaned_input["InternetService"] == "Fiber optic":
        tips.append(
            "Audit connection quality, recent outages, and perceived value of the monthly plan before offering price concessions."
        )
    if cleaned_input["InternetService"] != "No" and cleaned_input["TechSupport"] == "No":
        tips.append(
            "Offer a complimentary trial of Tech Support — in historical data, Fiber customers with Tech Support showed much lower churn."
        )
    if cleaned_input["InternetService"] != "No" and cleaned_input["OnlineSecurity"] == "No":
        tips.append(
            "Bundle or trial Online Security to increase practical account protection and service value."
        )
    if cleaned_input["PaymentMethod"] == "Electronic check":
        tips.append(
            "Invite the customer to switch to automatic bank transfer or card autopay (optional small bill credit) to reduce payment friction."
        )

    if not tips:
        tips.append(
            "Flag for a human customer-success review to check service tickets, billing surprises, or renewal timing."
        )
    return tips[:4]


def predict_churn(
    customer_input: dict[str, Any],
    artifacts: LoadedArtifacts | None = None,
    threshold: float = 0.50,
    include_explanation: bool = True,
) -> dict[str, Any]:
    """Validate inputs, run inference, and return prediction + explanation."""
    if not (0.05 <= threshold <= 0.95):
        raise ValueError(f"Decision threshold must be between 0.05 and 0.95; got {threshold}.")

    if artifacts is None:
        artifacts = load_artifacts()

    features = artifacts.metadata["input_features"]
    cleaned, warnings = validate_customer_input(customer_input, features)

    row_df = pd.DataFrame([cleaned])[features]
    X_transformed = artifacts.preprocessor.transform(row_df)
    churn_prob = float(artifacts.model.predict_proba(X_transformed)[0, 1])

    predicted_churn = "Yes" if churn_prob >= threshold else "No"
    risk_tier = classify_risk_tier(churn_prob)

    factors = (
        explain_single_prediction(cleaned, churn_prob, artifacts)
        if include_explanation
        else []
    )
    recommendations = build_tailored_recommendations(cleaned, risk_tier)

    return {
        "prediction": predicted_churn,
        "churn_probability": round(churn_prob, 4),
        "churn_probability_pct": round(churn_prob * 100.0, 2),
        "threshold_used": round(float(threshold), 2),
        "risk_tier": risk_tier,
        "model_name": artifacts.metadata["selected_model_name"],
        "validated_input": cleaned,
        "warnings": warnings,
        "top_factors": factors,
        "recommendations": recommendations,
        "disclaimer": (
            "This score is a probabilistic estimate based on historical sample patterns, "
            "not a guarantee that the customer will churn or stay. Pair with human review."
        ),
    }


# Ready-to-load realistic demo profiles for the Streamlit app & CLI smoke test
DEMO_PROFILES: dict[str, dict[str, Any]] = {
    "High-Risk New Fiber Customer": {
        "gender": "Female",
        "SeniorCitizen": "Yes",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 94.80,
        "TotalCharges": 284.40,
    },
    "Mid-Risk DSL Customer": {
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 10,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 54.50,
        "TotalCharges": 545.00,
    },
    "Low-Risk Loyal Two-Year Customer": {
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 79.20,
        "TotalCharges": 5068.80,
    },
}


if __name__ == "__main__":
    arts = load_artifacts()
    print(f"Loaded model: {arts.metadata['selected_model_name']}")
    for name, profile in DEMO_PROFILES.items():
        res = predict_churn(profile, artifacts=arts)
        print(
            f"\n[{name}]\n"
            f"  Prediction: {res['prediction']} | Prob: {res['churn_probability_pct']:.2f}% | "
            f"Risk: {res['risk_tier']}"
        )
        for f in res["top_factors"][:3]:
            print(
                f"    - {f['label']}: {f['current_value']} vs {f['reference_value']} "
                f"({f['delta_pp']:+.1f} pp)"
            )
