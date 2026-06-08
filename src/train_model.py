"""
train_model.py
--------------
Trains Logistic Regression, Random Forest, and XGBoost classifiers,
evaluates them, saves the best model, and exports feature importances.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import (
    classification_report, roc_auc_score, confusion_matrix,
    RocCurveDisplay, precision_recall_curve, average_precision_score,
)
from xgboost               import XGBClassifier
from imblearn.over_sampling import SMOTE

import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import run_pipeline

# ── Config ───────────────────────────────────────────────────────
DATA_PATH    = "data/telco_customer_churn.csv"
MODEL_DIR    = "models"
REPORT_DIR   = "reports"
RANDOM_STATE = 42


def get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=0.5, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=3,          # handles class imbalance
            use_label_encoder=False, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    os.makedirs(MODEL_DIR,  exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    # Apply SMOTE on training data
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"[train] After SMOTE → {X_res.shape[0]} training samples "
          f"(churn rate: {y_res.mean():.1%})")

    models   = get_models()
    results  = {}
    best_auc = 0.0
    best_name = None

    for name, model in models.items():
        print(f"\n[train] ── {name} ──")
        model.fit(X_res, y_res)

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        auc     = roc_auc_score(y_test, y_proba)
        ap      = average_precision_score(y_test, y_proba)

        print(classification_report(y_test, y_pred, target_names=["No Churn","Churn"]))
        print(f"  ROC-AUC : {auc:.4f}   Avg Precision: {ap:.4f}")

        results[name] = {"auc": auc, "avg_precision": ap, "model": model,
                         "y_pred": y_pred, "y_proba": y_proba}

        joblib.dump(model, os.path.join(MODEL_DIR, f"{name}.pkl"))

        if auc > best_auc:
            best_auc  = auc
            best_name = name

    # ── Save best model separately ────────────────────────────────
    best_model = results[best_name]["model"]
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))

    meta = {
        "best_model":   best_name,
        "best_auc":     best_auc,
        "feature_names": feature_names,
        "all_results":  {k: {"auc": v["auc"], "avg_precision": v["avg_precision"]}
                         for k, v in results.items()},
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[train] ✔ Best model: {best_name}  (AUC={best_auc:.4f})")

    # ── Plots ─────────────────────────────────────────────────────
    _plot_roc_curves(results, y_test)
    _plot_confusion_matrices(results, y_test)
    _plot_feature_importance(best_name, best_model, feature_names)
    _plot_model_comparison(results)

    return results, best_name, best_model


def _plot_roc_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563eb", "#16a34a", "#dc2626"]
    for (name, res), color in zip(results.items(), colors):
        display = RocCurveDisplay.from_predictions(
        y_test,
        res["y_proba"],
        name=f"{name} (AUC={res['auc']:.3f})",
        ax=ax
)
    display.line_.set_color(color)

    ax.plot([0,1],[0,1],"k--", lw=1)
    ax.set_title("ROC Curves – All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "roc_curves.png"), dpi=150)
    plt.close()


def _plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No","Yes"], yticklabels=["No","Yes"])
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_feature_importance(name, model, feature_names, top_n=20):
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_[0])
    else:
        return

    fi = pd.Series(imp, index=feature_names).nlargest(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))
    fi.plot(kind="barh", ax=ax, color=colors)
    ax.set_title(f"Top {top_n} Feature Importances – {name}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # Save as JSON too
    fi_all = pd.Series(imp, index=feature_names).sort_values(ascending=False)
    with open(os.path.join(REPORT_DIR, "feature_importance.json"), "w") as f:
        json.dump(fi_all.to_dict(), f, indent=2)


def _plot_model_comparison(results):
    names = list(results.keys())
    aucs  = [results[n]["auc"] for n in names]
    aps   = [results[n]["avg_precision"] for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w/2, aucs, w, label="ROC-AUC",   color="#2563eb", alpha=0.85)
    b2 = ax.bar(x + w/2, aps,  w, label="Avg Precision", color="#16a34a", alpha=0.85)
    ax.bar_label(b1, fmt="%.3f", padding=2)
    ax.bar_label(b2, fmt="%.3f", padding=2)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score"); ax.legend()
    ax.set_title("Model Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, feat_names, encoders = run_pipeline(
        raw_path = DATA_PATH,
        save_dir = "data",
    )
    train_and_evaluate(X_train, X_test, y_train, y_test, feat_names)
