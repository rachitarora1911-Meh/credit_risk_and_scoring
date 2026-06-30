"""
score.py
========
Turn the model's default probability into something a lender can act on:

  * a credit score on a familiar 300-900 scale (higher = safer),
  * a simple risk band (Poor / Fair / Good / Excellent),
  * an approve / reject decision,
  * the top reasons behind a rejection (from SHAP), in plain words.

Run directly for a quick demo on two real test applicants.
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import shap
import xgboost as xgb

import data

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# 300-900 score: score = 900 - probability_of_default * 600.
SCORE_MIN, SCORE_MAX, SPAN = 300, 900, 600
BANDS = [(300, 499, "Poor"), (500, 649, "Fair"), (650, 749, "Good"), (750, 900, "Excellent")]
REJECT = {"Poor"}

# Friendlier names for the German Credit attributes (used in reason codes).
FRIENDLY = {
    "checking_status": "Checking account balance",
    "duration": "Loan duration",
    "credit_history": "Past credit history",
    "purpose": "Loan purpose",
    "credit_amount": "Loan amount",
    "savings_status": "Savings level",
    "employment": "Employment length",
    "installment_commitment": "Instalment as % of income",
    "personal_status": "Personal/marital status",
    "other_parties": "Guarantors / co-applicants",
    "residence_since": "Years at current address",
    "property_magnitude": "Property owned",
    "age": "Age",
    "other_payment_plans": "Other loans outstanding",
    "housing": "Housing situation",
    "existing_credits": "Existing credits at this bank",
    "job": "Job type",
    "num_dependents": "Number of dependents",
    "own_telephone": "Has a telephone",
    "foreign_worker": "Foreign worker",
}


def prob_to_score(p):
    return float(np.clip(SCORE_MAX - p * SPAN, SCORE_MIN, SCORE_MAX))


def score_to_band(score):
    band = BANDS[0][2]
    for lo, _, label in BANDS:
        if score >= lo:
            band = label
    return band


def _humanize(feature: str) -> str:
    """Map a one-hot feature name back to a readable reason."""
    for base, nice in FRIENDLY.items():
        if feature == base:
            return nice
        if feature.startswith(base + "_"):
            value = feature[len(base) + 1:].replace("lt", "<").replace("gt", ">")
            return f"{nice} ({value})"
    return feature


_CACHE = {}


def _load():
    if _CACHE:
        return _CACHE
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(MODEL_DIR, "model.json"))
    cols = joblib.load(os.path.join(MODEL_DIR, "columns.joblib"))
    _CACHE.update(model=model, cols=cols, explainer=shap.TreeExplainer(model))
    return _CACHE


def score_applicant(row_df):
    """Score one applicant (a 1-row encoded dataframe aligned to model columns)."""
    a = _load()
    X = row_df.reindex(columns=a["cols"], fill_value=0)
    p = float(a["model"].predict_proba(X)[:, 1][0])
    score = prob_to_score(p)
    band = score_to_band(score)
    approved = band not in REJECT

    reasons = []
    if not approved:
        sv = a["explainer"](X).values[0]
        # Most positive SHAP values = strongest pushes toward default.
        for j in np.argsort(sv)[::-1]:
            if sv[j] <= 0:
                break
            reasons.append(_humanize(a["cols"][j]))
            if len(reasons) == 3:
                break

    return {
        "probability_of_default": round(p, 3),
        "credit_score": int(round(score)),
        "risk_band": band,
        "decision": "APPROVED" if approved else "REJECTED",
        "reasons": reasons,
    }


def _demo():
    X_train, X_test, y_train, y_test, raw = data.get_splits()
    a = _load()
    p = a["model"].predict_proba(X_test)[:, 1]
    # Show one likely-approve (lowest PD) and one likely-reject (highest PD).
    for label, i in [("LOW-RISK applicant", int(np.argmin(p))),
                     ("HIGH-RISK applicant", int(np.argmax(p)))]:
        res = score_applicant(X_test.iloc[[i]])
        print(f"\n=== {label} ===")
        print(f"  Credit score : {res['credit_score']}  ({res['risk_band']})")
        print(f"  Decision     : {res['decision']}")
        print(f"  Default prob : {res['probability_of_default']}")
        if res["reasons"]:
            print("  Rejected because:")
            for k, r in enumerate(res["reasons"], 1):
                print(f"    ({k}) {r}")


if __name__ == "__main__":
    _demo()
    print("\nOK")
