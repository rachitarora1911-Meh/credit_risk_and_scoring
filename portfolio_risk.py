"""
portfolio_risk.py
=================
A simple, lender's-eye view of the scored loan book: if we approved these loans,
how much money would we expect to lose, and where does the risk sit?

For each applicant in the held-out test set we have:
  * a predicted default probability (PD) from the model,
  * the requested loan amount (the money at risk).

Expected loss for a loan = PD x LGD x loan amount, where LGD (loss given
default) is the share of the loan we don't recover if it defaults. We use a
common rule-of-thumb LGD of 60%.

We then group loans by risk band to see how losses concentrate, and add a simple
stress case (defaults 1.5x worse than predicted) to check resilience.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import data
import score as sc

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

LGD = 0.60          # assume 60% of a defaulted loan is lost
STRESS = 1.5        # stress case: defaults 1.5x the model estimate


def build_book() -> pd.DataFrame:
    """Score the test-set loans and attach amount, band and expected loss."""
    X_train, X_test, y_train, y_test, raw = data.get_splits()
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(MODEL_DIR, "model.json"))
    pd_hat = model.predict_proba(X_test)[:, 1]

    book = pd.DataFrame({
        "loan_amount": raw["credit_amount"].values,
        "pd": pd_hat,
        "actual_default": y_test.values,
    })
    book["credit_score"] = [sc.prob_to_score(p) for p in pd_hat]
    book["risk_band"] = [sc.score_to_band(s) for s in book["credit_score"]]
    book["expected_loss"] = book["pd"] * LGD * book["loan_amount"]
    book["stress_loss"] = np.minimum(book["pd"] * STRESS, 1.0) * LGD * book["loan_amount"]
    return book


def summarize(book: pd.DataFrame):
    total_exposure = book["loan_amount"].sum()
    total_el = book["expected_loss"].sum()
    total_stress = book["stress_loss"].sum()

    print("=== PORTFOLIO SUMMARY (held-out test loans) ===")
    print(f"  Loans                 : {len(book):,}")
    print(f"  Total exposure        : {total_exposure:,.0f}")
    print(f"  Expected loss         : {total_el:,.0f}  "
          f"({total_el/total_exposure:.1%} of exposure)")
    print(f"  Stress loss (1.5x PD) : {total_stress:,.0f}  "
          f"({total_stress/total_exposure:.1%} of exposure)")

    # Order bands worst -> best for a readable table.
    order = ["Poor", "Fair", "Good", "Excellent"]
    grp = (book.groupby("risk_band")
           .agg(loans=("pd", "size"),
                exposure=("loan_amount", "sum"),
                avg_pd=("pd", "mean"),
                expected_loss=("expected_loss", "sum"))
           .reindex([b for b in order if b in book["risk_band"].unique()]))
    grp["loss_rate"] = grp["expected_loss"] / grp["exposure"]

    print("\n  By risk band:")
    print(f"  {'Band':10s} {'Loans':>6s} {'Exposure':>12s} {'Avg PD':>8s} "
          f"{'Exp.Loss':>12s} {'LossRate':>9s}")
    for band, r in grp.iterrows():
        print(f"  {band:10s} {int(r['loans']):6d} {r['exposure']:12,.0f} "
              f"{r['avg_pd']:8.1%} {r['expected_loss']:12,.0f} {r['loss_rate']:9.1%}")
    return grp


def plot_by_band(grp: pd.DataFrame):
    bands = list(grp.index)
    x = np.arange(len(bands))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].bar(x, grp["exposure"], color="#457b9d")
    ax[0].set_xticks(x); ax[0].set_xticklabels(bands)
    ax[0].set_title("Exposure by risk band")
    ax[0].set_ylabel("Loan amount")
    ax[1].bar(x, grp["loss_rate"] * 100, color="#bc4749")
    ax[1].set_xticks(x); ax[1].set_xticklabels(bands)
    ax[1].set_title("Expected loss rate by risk band")
    ax[1].set_ylabel("% of exposure")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "portfolio_risk.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    book = build_book()
    grp = summarize(book)
    plot_by_band(grp)
    print("\nSaved portfolio_risk.png")
    print("OK")
