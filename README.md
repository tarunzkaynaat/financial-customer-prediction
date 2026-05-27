# 🏦 Predictive Modeling for Bank Term Deposit Campaigns

> A machine learning pipeline that predicts whether a bank customer will subscribe to a term deposit, based on demographic, financial, and campaign interaction data.

---

## 📌 Overview

This project tackles a **binary classification problem** using real-world bank telemarketing data. By analyzing customer profiles and past campaign interactions, the model helps financial institutions identify high-potential customers — improving targeting efficiency and reducing campaign costs.

| | |
|---|---|
| **Task** | Binary Classification (subscribed: yes / no) |
| **Primary Metric** | F1 Score / AUC-ROC |
| **Best Model** | LightGBM (tuned) |
| **Dataset Source** | [Kaggle Competition](https://www.kaggle.com/competitions/predict-the-success-of-bank-telemarketing) |

---

## 📁 Repository Structure

```
bank-term-deposit-prediction/
│
├── data/
│   ├── train.csv        # ⚠️ not committed — download from Kaggle
│   └── test.csv         # ⚠️ not committed — download from Kaggle
│
├── notebooks/
│   └── financial-customer-prediction.ipynb        # main notebook
│
├── outputs/
│   └── submission.csv          # Kaggle submission file
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Pipeline Summary

### 1. Exploratory Data Analysis
- Target distribution analysis (class imbalance detected)
- Correlation heatmap of numerical features
- Categorical feature distributions (job, marital status, education, etc.)
- Key finding: no missing values in numerical columns; `job`, `contact`, `education`, `poutcome` had nulls

### 2. Preprocessing & Feature Engineering
- Missing values filled with `'unknown'`
- `last contact date` → converted to `lastcontactdays` (days since last contact)
- Binary columns (`default`, `housing`, `loan`) label-encoded
- Remaining categoricals one-hot encoded
- `pdays = -1` replaced with `0` (no previous contact)
- `balance` scaled with **RobustScaler** (handles outliers)
- Remaining numeric features scaled with **MinMaxScaler**

### 3. Modeling

| Model | Notes |
|---|---|
| Logistic Regression | Baseline |
| Random Forest | Ensemble baseline |
| **LightGBM (tuned)** | Best performer — final model |

**LightGBM Hyperparameter Search** via `RandomizedSearchCV`:
- `num_leaves`, `max_depth`, `learning_rate`, `n_estimators`
- `lambda_l2` regularization, `bagging_fraction`, `feature_fraction`
- Scoring: AUC-ROC | CV: 2-fold | `class_weight='balanced'`

---

## 🏆 Final Model Parameters

```python
params = {
    'boosting_type': 'gbdt',
    'objective': 'binary',
    'metric': 'auc',
    'num_leaves': 80,
    'max_depth': 8,
    'learning_rate': 0.005,
    'n_estimators': 2500,
    'min_child_samples': 18,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 3,
    'lambda_l2': 0.15,
    'class_weight': 'balanced'
}
```

---

## 📊 Key Features (by Importance)

Top predictors identified by the LightGBM model:
- `duration` — last contact duration (seconds)
- `lastcontactdays` — days since most recent contact
- `balance` — customer account balance
- `age` — customer age
- `pdays` / `previous` — previous campaign contact info
- `poutcome_success` — outcome of prior campaign

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
lightgbm
seaborn
matplotlib
jupyter

```
## 🚀 Getting Started
1. Clone the repo
2. Run `pip install -r requirements.txt`
3. Open and run the notebook

---

## 🔮 Potential Upgrades

See the [Upgrade Roadmap](#-upgrade-roadmap) section below for planned improvements.

---

## 📈 Upgrade Roadmap

| Priority | Upgrade | Description |
|---|---|---|
| 🔴 High | **SMOTE / Class Balancing** | Address class imbalance more rigorously with oversampling |
| 🔴 High | **Threshold Tuning** | Optimize decision threshold for F1/business cost trade-off |
| 🟡 Medium | **XGBoost / CatBoost Ensemble** | Stack LightGBM with other boosters |
| 🟡 Medium | **Optuna Hyperparameter Tuning** | Replace RandomizedSearchCV with Bayesian optimization |
| 🟡 Medium | **Cross-Validation (5-fold)** | More robust evaluation than 2-fold |
| 🟡 Medium | **SHAP Explainability** | Per-prediction feature importance for interpretability |
| 🟢 Low | **MLflow Experiment Tracking** | Log runs, metrics, and parameters |
| 🟢 Low | **Streamlit App** | Interactive demo where users input customer data and get prediction |
| 🟢 Low | **Feature Selection** | Remove low-importance features to reduce dimensionality |
| 🟢 Low | **Pipelines with sklearn** | Wrap preprocessing + model into a single `Pipeline` object |

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙋 Author

Tarunpreet Singh 
[GitHub](https://github.com/tarunzkaynaat) · [Kaggle](https://www.kaggle.com/tarunarora6029) · [LinkedIn](https://linkedin.com/in/tarunzkaynaat)
