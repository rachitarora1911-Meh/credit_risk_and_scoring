"""
model.py
========
Train a credit-default classifier on the German Credit data and report how well
it separates good from bad applicants.

Kept deliberately simple for a personal project:
  * one model — XGBoost (a strong, standard choice for tabular credit data)
  * class imbalance handled with scale_pos_weight (30% of applicants default)
  * a small randomized hyper-parameter search (not a giant grid)
  * honest evaluation on a held-out test set: AUC, KS, precision/recall/F1,
    confusion matrix, ROC curve
  * SHAP plots so every prediction is explainable

Saves the trained model and the test-set probabilities for the scoring and
portfolio scripts.
"""

from __future__ import annotations

import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import xgboost as xgb
from scipy.stats import randint, uniform
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV

import data

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def ks_statistic(y, p) -> float:
    """KS = the biggest gap between good and bad applicants along the score.
    A common credit-risk measure of separation (higher is better)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def train():
    X_train, X_test, y_train, y_test, _ = data.get_splits()

    # scale_pos_weight tilts the model to pay attention to the rarer "default"
    # class (about 30% of applicants).
    spw = (y_train == 0).sum() / (y_train == 1).sum()

    base = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=spw,
        random_state=data.SEED,
    )

    # Small randomized search over sensible ranges — enough tuning to matter,
    # not so much that it's overkill for 1,000 rows.
    search = RandomizedSearchCV(
        base,
        param_distributions={
            "n_estimators": randint(100, 400),
            "max_depth": randint(2, 6),
            "learning_rate": uniform(0.01, 0.2),
            "subsample": uniform(0.7, 0.3),
            "colsample_bytree": uniform(0.7, 0.3),
            "min_child_weight": randint(1, 8),
        },
        n_iter=25,
        scoring="roc_auc",
        cv=5,
        random_state=data.SEED,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    print(f"Best CV AUC: {search.best_score_:.3f}")

    # ---- evaluate on the held-out test set ----
    p_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, p_test)
    ks = ks_statistic(y_test, p_test)
    print(f"\nTest AUC : {auc:.3f}")
    print(f"Test KS  : {ks:.3f}")
    print("\nClassification report (threshold 0.5):")
    print(classification_report(y_test, (p_test >= 0.5).astype(int),
                                target_names=["repaid", "default"]))

    _plot_roc(y_test, p_test, auc)
    _plot_confusion(y_test, p_test)
    _plot_shap(model, X_test)

    model.save_model(os.path.join(MODEL_DIR, "model.json"))
    joblib.dump(list(X_train.columns), os.path.join(MODEL_DIR, "columns.joblib"))
    np.savez(os.path.join(MODEL_DIR, "test_pred.npz"),
             p=p_test, y=y_test.values)
    print("\nSaved model + plots.")
    return model


def _plot_roc(y, p, auc):
    fpr, tpr, _ = roc_curve(y, p)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"XGBoost (AUC={auc:.3f})", color="#2a6f97")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve — default prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "roc_curve.png"), dpi=130)
    plt.close()


def _plot_confusion(y, p, thr=0.5):
    cm = confusion_matrix(y, (p >= thr).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["repaid", "default"]).plot(
        cmap="Blues", colorbar=False)
    plt.title("Confusion matrix (threshold 0.5)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "confusion_matrix.png"), dpi=130)
    plt.close()


def _plot_shap(model, X_test):
    explainer = shap.TreeExplainer(model)
    sv = explainer(X_test)
    shap.summary_plot(sv, X_test, show=False, max_display=12)
    plt.title("What drives the default prediction (SHAP)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "shap_summary.png"), dpi=130,
                bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    train()
    print("OK")
