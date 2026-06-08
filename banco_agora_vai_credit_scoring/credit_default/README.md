# 🏦 Banco Agora Vai — Sistema de Score de Inadimplência

Sistema completo de Machine Learning para predição de risco de inadimplência em cartão de crédito.

---

## 📁 Estrutura do Projeto

```
credit_default/
├── data/
│   └── default_of_credit_card_clients.csv   # Dataset UCI (30.000 clientes)
├── models/
│   ├── best_model.pkl        # Modelo campeão (serializado)
│   ├── scaler.pkl            # StandardScaler treinado
│   ├── feature_names.json    # Ordem das features
│   └── model_summary.json    # Métricas do modelo
├── outputs/
│   ├── 01_model_comparison.png     # ROC + Precision-Recall
│   └── 02_best_model_analysis.png  # Análise completa do melhor modelo
├── src/
│   ├── pipeline.py    # Pipeline completo de treino e seleção
│   └── inference.py   # Módulo de inferência em produção
├── requirements.txt
└── README.md
```

---

## 🚀 Instalação

```bash
pip install -r requirements.txt
```

---

## ▶️ Pipeline Completo

```bash
# Treinar todos os modelos e salvar o melhor
python src/pipeline.py
```

O pipeline executa:
1. **Carregamento e EDA** dos dados
2. **Feature Engineering** (utilização, atrasos, ratio de pagamento)
3. **Treino** de 5 modelos: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM
4. **Calibração** de probabilidades (isotonic regression)
5. **Seleção** pelo maior ROC-AUC no conjunto de validação
6. **Avaliação final** no conjunto de teste hold-out
7. **Geração de gráficos** de análise
8. **Persistência** do modelo, scaler e metadados

---

## 🔮 Módulo de Inferência

### Predição via CSV
```bash
python src/inference.py --input data/novos_clientes.csv --output resultados.csv
```

### Predição via JSON (1 cliente)
```bash
python src/inference.py --json '{
  "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
  "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 18000, "BILL_AMT2": 17000, "BILL_AMT3": 16500,
  "BILL_AMT4": 15000, "BILL_AMT5": 14000, "BILL_AMT6": 13000,
  "PAY_AMT1": 3000, "PAY_AMT2": 2800, "PAY_AMT3": 2500,
  "PAY_AMT4": 2500, "PAY_AMT5": 2000, "PAY_AMT6": 2000
}'
```

### Saída esperada
```
===================================================
  Banco Agora Vai — Resultado de Score de Crédito
===================================================
  Modelo: LightGBM
  ROC-AUC (test): 0.7823
===================================================

  Cliente #0
  Score de Inadimplência : 18.34%
  Risco                  : 🟡 BAIXO
  Predição               : ✅ ADIMPLENTE
```

---

## 📊 Outputs Gerados

| Arquivo | Conteúdo |
|---------|----------|
| `01_model_comparison.png` | Curvas ROC e Precision-Recall de todos os modelos |
| `02_best_model_analysis.png` | Matriz de confusão, distribuição de scores, calibração, decis de risco, feature importance |

---

## 🏆 Resultados Típicos

| Modelo | ROC-AUC | Avg Precision |
|--------|---------|---------------|
| LightGBM | **~0.782** | **~0.556** |
| XGBoost | ~0.778 | ~0.549 |
| Gradient Boosting | ~0.772 | ~0.540 |
| Random Forest | ~0.764 | ~0.528 |
| Logistic Regression | ~0.720 | ~0.485 |

---

## 📐 Features Utilizadas

**Originais:** LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0–PAY_6, BILL_AMT1–6, PAY_AMT1–6

**Engenheiradas:**
- `UTIL_RATIO` — Razão utilização média do limite
- `PAY_RATIO` — Razão total pago / total faturado
- `AVG_BILL / AVG_PAY` — Médias de fatura e pagamento
- `OVERDUE_COUNT` — Nº de meses com atraso
- `MAX_OVERDUE` — Maior atraso registrado

---

## 📋 Buckets de Risco

| Score | Risco | Ícone |
|-------|-------|-------|
| 0–10% | MUITO BAIXO | 🟢 |
| 10–25% | BAIXO | 🟡 |
| 25–45% | MÉDIO | 🟠 |
| 45–65% | ALTO | 🔴 |
| ≥65% | MUITO ALTO | 🔴🔴 |

---

## 📦 Dataset

- **Fonte:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- **Referência:** Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications.
- **30.000 clientes**, Taiwan, período 2005–2006
- **Taxa de inadimplência base:** ~22%
