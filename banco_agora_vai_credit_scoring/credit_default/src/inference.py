"""
Módulo de Inferência — Banco Agora Vai
Prediz risco de inadimplência para novos clientes.

Uso:
    python src/inference.py --input data/novos_clientes.csv
    python src/inference.py --json '{"LIMIT_BAL":50000,"SEX":2,...}'
"""

import argparse
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"


# ─────────────────────────────────────────────
# Risk Buckets
# ─────────────────────────────────────────────
RISK_BUCKETS = [
    (0.00, 0.10, "MUITO BAIXO",  "🟢"),
    (0.10, 0.25, "BAIXO",        "🟡"),
    (0.25, 0.45, "MÉDIO",        "🟠"),
    (0.45, 0.65, "ALTO",         "🔴"),
    (0.65, 1.01, "MUITO ALTO",   "🔴🔴"),
]

def score_to_bucket(p: float) -> dict:
    for lo, hi, label, icon in RISK_BUCKETS:
        if lo <= p < hi:
            return {"risk_label": label, "icon": icon, "range": f"{lo:.0%}–{hi:.0%}"}
    return {"risk_label": "MUITO ALTO", "icon": "🔴🔴", "range": "≥65%"}


# ─────────────────────────────────────────────
# Load Artifacts
# ─────────────────────────────────────────────

def load_artifacts():
    with open(MODELS_DIR / "best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(MODELS_DIR / "feature_names.json") as f:
        feature_names = json.load(f)
    with open(MODELS_DIR / "model_summary.json") as f:
        summary = json.load(f)
    return model, scaler, feature_names, summary


# ─────────────────────────────────────────────
# Feature Engineering (same as pipeline)
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"]  = df["MARRIAGE"].replace({0: 3})

    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_cols  = [f"PAY_AMT{i}"  for i in range(1, 7)]

    df["AVG_BILL"]    = df[bill_cols].mean(axis=1)
    df["AVG_PAY"]     = df[pay_cols].mean(axis=1)
    df["UTIL_RATIO"]  = (df["AVG_BILL"] / df["LIMIT_BAL"].replace(0, np.nan)).clip(-1, 5)
    df["TOTAL_BILL"]  = df[bill_cols].sum(axis=1)
    df["TOTAL_PAY"]   = df[pay_cols].sum(axis=1)
    df["PAY_RATIO"]   = (df["TOTAL_PAY"] / (df["TOTAL_BILL"].replace(0, np.nan))).clip(-1, 5)

    pay_status = [f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]]
    df["OVERDUE_COUNT"] = (df[pay_status] > 0).sum(axis=1)
    df["MAX_OVERDUE"]   = df[pay_status].max(axis=1)
    return df


# ─────────────────────────────────────────────
# Core Prediction Function
# ─────────────────────────────────────────────

def predict(df_input: pd.DataFrame) -> pd.DataFrame:
    """
    Recebe um DataFrame de clientes e retorna:
      - default_score   : probabilidade de inadimplência [0, 1]
      - risk_label      : categoria de risco
      - prediction      : 0 = adimplente, 1 = inadimplente (threshold 0.5)
    """
    model, scaler, feature_names, summary = load_artifacts()

    df = engineer_features(df_input)

    # Ensure column order matches training
    missing = set(feature_names) - set(df.columns)
    for col in missing:
        df[col] = 0  # impute missing features with 0
    df = df[feature_names]
    df = df.fillna(df.median(numeric_only=True))

    X_scaled = scaler.transform(df)
    probas    = model.predict_proba(X_scaled)[:, 1]

    results = pd.DataFrame({
        "default_score": probas.round(4),
        "prediction":    (probas >= 0.5).astype(int),
        "risk_label":    [score_to_bucket(p)["risk_label"] for p in probas],
        "risk_icon":     [score_to_bucket(p)["icon"]       for p in probas],
    })
    return results


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Banco Agora Vai — Predição de Inadimplência"
    )
    parser.add_argument("--input", type=str, help="CSV com dados de clientes")
    parser.add_argument("--json",  type=str, help="JSON com dados de 1 cliente")
    parser.add_argument("--output", type=str, default=None, help="Salvar resultados em CSV")
    args = parser.parse_args()

    if args.json:
        data = json.loads(args.json)
        df_input = pd.DataFrame([data])
    elif args.input:
        df_input = pd.read_csv(args.input)
        if "DEFAULT" in df_input.columns:
            df_input = df_input.drop(columns=["DEFAULT"])
        if "ID" in df_input.columns:
            df_input = df_input.drop(columns=["ID"])
    else:
        # Demo: random synthetic client
        print("Nenhum input fornecido — usando cliente sintético de demonstração.")
        df_input = pd.DataFrame([{
            "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
            "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": 18000, "BILL_AMT2": 17000, "BILL_AMT3": 16500,
            "BILL_AMT4": 15000, "BILL_AMT5": 14000, "BILL_AMT6": 13000,
            "PAY_AMT1": 3000,  "PAY_AMT2": 2800,  "PAY_AMT3": 2500,
            "PAY_AMT4": 2500,  "PAY_AMT5": 2000,  "PAY_AMT6": 2000,
        }])

    results = predict(df_input)

    # Load model summary
    with open(MODELS_DIR / "model_summary.json") as f:
        summary = json.load(f)

    print("\n" + "=" * 55)
    print("  Banco Agora Vai — Resultado de Score de Crédito")
    print("=" * 55)
    print(f"  Modelo: {summary['model_name']}")
    print(f"  ROC-AUC (test): {summary['roc_auc']:.4f}")
    print("=" * 55)

    for i, row in results.iterrows():
        client_id = df_input.index[i] if hasattr(df_input, "index") else i
        print(f"\n  Cliente #{client_id}")
        print(f"  Score de Inadimplência : {row['default_score']:.2%}")
        print(f"  Risco                  : {row['risk_icon']} {row['risk_label']}")
        print(f"  Predição               : {'⚠ INADIMPLENTE' if row['prediction'] == 1 else '✅ ADIMPLENTE'}")

    if args.output:
        out = pd.concat([df_input.reset_index(drop=True), results], axis=1)
        out.to_csv(args.output, index=False)
        print(f"\n💾 Resultados salvos em: {args.output}")

    print("\n" + "=" * 55)
    return results


if __name__ == "__main__":
    main()
