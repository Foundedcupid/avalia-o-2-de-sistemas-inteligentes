"""
Credit Card Default Risk Pipeline
Banco Agora Vai - Sistema de Scoring de Inadimplência
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import pickle
import json

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
import xgboost as xgb
import lightgbm as lgb

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# 1. DATA LOADING & EXPLORATION
# ─────────────────────────────────────────────

def load_data(path: str | Path) -> pd.DataFrame:
    # Try single-header first, fall back to double-header (original UCI .xls export)
    df = pd.read_csv(path)
    if "default payment next month" not in df.columns and df.iloc[0, 0] in ("ID", "X1"):
        df = pd.read_csv(path, header=1)
    df = df.rename(columns={"default payment next month": "DEFAULT"})
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    print(f"Dataset shape: {df.shape}")
    print(f"Default rate: {df['DEFAULT'].mean():.2%}")
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    df = df.copy()

    # Fix known mis-coded categories (SEX, EDUCATION, MARRIAGE)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})  # collapse unknowns into 'other'
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # Feature engineering
    # Average utilization ratio
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_cols  = [f"PAY_AMT{i}"  for i in range(1, 7)]
    df["AVG_BILL"]    = df[bill_cols].mean(axis=1)
    df["AVG_PAY"]     = df[pay_cols].mean(axis=1)
    df["UTIL_RATIO"]  = (df["AVG_BILL"] / df["LIMIT_BAL"].replace(0, np.nan)).clip(-1, 5)
    df["TOTAL_BILL"]  = df[bill_cols].sum(axis=1)
    df["TOTAL_PAY"]   = df[pay_cols].sum(axis=1)
    df["PAY_RATIO"]   = (df["TOTAL_PAY"] / (df["TOTAL_BILL"].replace(0, np.nan))).clip(-1, 5)
    # Overdue months count
    pay_status = [f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]]
    df["OVERDUE_COUNT"] = (df[pay_status] > 0).sum(axis=1)
    df["MAX_OVERDUE"]   = df[pay_status].max(axis=1)

    df = df.fillna(df.median(numeric_only=True))
    return df


def split_features_target(df):
    X = df.drop(columns=["DEFAULT"])
    y = df["DEFAULT"]
    return X, y


# ─────────────────────────────────────────────
# 3. MODEL TRAINING & SELECTION
# ─────────────────────────────────────────────

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=0.1, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=8,
                                                   min_samples_leaf=20, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                                       learning_rate=0.05, random_state=42),
    "XGBoost":             xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                              subsample=0.8, colsample_bytree=0.8,
                                              eval_metric="auc", use_label_encoder=False,
                                              random_state=42, n_jobs=-1),
    "LightGBM":            lgb.LGBMClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                               num_leaves=31, subsample=0.8,
                                               random_state=42, n_jobs=-1, verbose=-1),
}


def train_and_select(X_train, y_train, X_val, y_val, scaler):
    """Train all models, calibrate, return ranked results + best model."""
    results = {}
    X_train_s = scaler.transform(X_train)
    X_val_s   = scaler.transform(X_val)

    for name, clf in MODELS.items():
        print(f"  Training {name}...")
        clf.fit(X_train_s, y_train)
        # Probability calibration via isotonic regression
        cal = CalibratedClassifierCV(clf, method="isotonic", cv=3)
        cal.fit(X_train_s, y_train)

        proba = cal.predict_proba(X_val_s)[:, 1]
        auc   = roc_auc_score(y_val, proba)
        ap    = average_precision_score(y_val, proba)
        results[name] = {"model": cal, "auc": auc, "ap": ap, "proba_val": proba}
        print(f"    ROC-AUC={auc:.4f}  Avg-Precision={ap:.4f}")

    best_name = max(results, key=lambda n: results[n]["auc"])
    print(f"\n✅ Best model: {best_name} (AUC={results[best_name]['auc']:.4f})")
    return results, best_name


# ─────────────────────────────────────────────
# 4. EVALUATION & PLOTS
# ─────────────────────────────────────────────

def plot_all(results, best_name, X_test_s, y_test, feature_names, out_dir: Path):
    out_dir.mkdir(exist_ok=True)

    # ── Figure 1: ROC curves comparison ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = plt.cm.tab10.colors

    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, results[name]["model"].predict_proba(X_test_s)[:, 1])
        auc = results[name]["auc"]
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)

    axes[0].plot([0,1],[0,1],"k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves — Comparação de Modelos")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Precision-Recall
    for (name, res), color in zip(results.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, results[name]["model"].predict_proba(X_test_s)[:, 1])
        axes[1].plot(rec, prec, label=f"{name}", color=color, lw=2)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "01_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 2: Best model deep-dive ───────────────────────────────
    best = results[best_name]["model"]
    y_proba = best.predict_proba(X_test_s)[:, 1]
    y_pred  = (y_proba >= 0.5).astype(int)

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig)

    # Confusion matrix
    ax1 = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_test, y_pred)
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0,1]); ax1.set_yticks([0,1])
    ax1.set_xticklabels(["Adimplente", "Inadimplente"])
    ax1.set_yticklabels(["Adimplente", "Inadimplente"])
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=14)
    ax1.set_title(f"Matriz de Confusão\n{best_name}")
    ax1.set_xlabel("Predito"); ax1.set_ylabel("Real")

    # Score distribution
    ax2 = fig.add_subplot(gs[0, 1:])
    proba_def     = y_proba[y_test == 1]
    proba_nondef  = y_proba[y_test == 0]
    ax2.hist(proba_nondef, bins=50, alpha=0.6, label="Adimplente (0)",  color="steelblue", density=True)
    ax2.hist(proba_def,    bins=50, alpha=0.6, label="Inadimplente (1)", color="tomato",   density=True)
    ax2.axvline(0.5, color="black", ls="--", label="Threshold 0.5")
    ax2.set_xlabel("Score de Inadimplência (Probabilidade)")
    ax2.set_ylabel("Densidade")
    ax2.set_title("Distribuição de Probabilidade por Classe")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # Calibration curve
    ax3 = fig.add_subplot(gs[1, 0])
    frac_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=10)
    ax3.plot(mean_pred, frac_pos, "s-", label=best_name, color="darkorange")
    ax3.plot([0,1],[0,1],"k--", label="Perfeito")
    ax3.set_xlabel("Score Médio Predito"); ax3.set_ylabel("Fração Positiva Real")
    ax3.set_title("Curva de Calibração")
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    # Risk score histogram (deciles)
    ax4 = fig.add_subplot(gs[1, 1])
    bins = np.percentile(y_proba, np.linspace(0, 100, 11))
    bins = np.unique(bins)
    groups = pd.cut(y_proba, bins=bins, include_lowest=True)
    default_rate_by_group = pd.Series(y_test.values).groupby(groups).mean()
    ax4.bar(range(len(default_rate_by_group)), default_rate_by_group.values,
            color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(default_rate_by_group))))
    ax4.set_xlabel("Decil de Score"); ax4.set_ylabel("Taxa de Inadimplência")
    ax4.set_title("Taxa Inadimplência por Decil")
    ax4.set_xticks(range(len(default_rate_by_group)))
    ax4.set_xticklabels([f"D{i+1}" for i in range(len(default_rate_by_group))], fontsize=8)
    ax4.grid(alpha=0.3, axis="y")

    # Feature importances (if tree-based)
    ax5 = fig.add_subplot(gs[1, 2])
    base = best.calibrated_classifiers_[0].estimator if hasattr(best, "calibrated_classifiers_") else best
    if hasattr(base, "feature_importances_"):
        fi = pd.Series(base.feature_importances_, index=feature_names).nlargest(15)
        fi.plot.barh(ax=ax5, color="steelblue")
        ax5.set_title("Top 15 Features (Importância)")
        ax5.set_xlabel("Importância")
        ax5.grid(alpha=0.3, axis="x")
    else:
        coef = pd.Series(np.abs(base.coef_[0]), index=feature_names).nlargest(15)
        coef.plot.barh(ax=ax5, color="steelblue")
        ax5.set_title("Top 15 Features (|coef|)")
        ax5.grid(alpha=0.3, axis="x")

    fig.suptitle(f"Banco Agora Vai — Sistema de Score de Inadimplência\nModelo: {best_name}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "02_best_model_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Plots saved to {out_dir}")


# ─────────────────────────────────────────────
# 5. PERSIST ARTIFACTS
# ─────────────────────────────────────────────

def save_artifacts(best_model, scaler, feature_names, metrics, best_name):
    with open(MODELS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(list(feature_names), f)
    summary = {
        "model_name": best_name,
        "roc_auc": round(metrics["auc"], 5),
        "avg_precision": round(metrics["ap"], 5),
    }
    with open(MODELS_DIR / "model_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"💾 Artifacts saved to {MODELS_DIR}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Banco Agora Vai — Credit Default Risk Pipeline")
    print("=" * 60)

    # ── Load
    csv_path = DATA_DIR / "default_of_credit_card_clients.csv"
    df = load_data(csv_path)

    # ── Preprocess
    df = preprocess(df)
    X, y = split_features_target(df)

    # ── Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    print(f"Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    # ── Scale
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_test_s = scaler.transform(X_test)

    # ── Train & select
    results, best_name = train_and_select(X_train, y_train, X_val, y_val, scaler)

    # ── Final evaluation on held-out test set
    best_model = results[best_name]["model"]
    y_proba = best_model.predict_proba(X_test_s)[:, 1]
    test_auc = roc_auc_score(y_test, y_proba)
    test_ap  = average_precision_score(y_test, y_proba)
    results[best_name]["auc"] = test_auc
    results[best_name]["ap"]  = test_ap
    print(f"\n📈 Final Test  ROC-AUC={test_auc:.4f}  Avg-Precision={test_ap:.4f}")
    print(classification_report(y_test, (y_proba >= 0.5).astype(int),
                                 target_names=["Adimplente", "Inadimplente"]))

    # ── Plots
    plot_all(results, best_name, X_test_s, y_test, X.columns,
             out_dir=ROOT / "outputs")

    # ── Save
    save_artifacts(best_model, scaler, X.columns,
                   {"auc": test_auc, "ap": test_ap}, best_name)
    print("\n✅ Pipeline concluído!")


if __name__ == "__main__":
    main()
