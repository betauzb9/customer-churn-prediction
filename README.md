[README.md](https://github.com/user-attachments/files/29547875/README.md)
# Customer Churn Prediction

Predicting which telecom customers are likely to cancel their subscription, using classification models trained on customer account and service data.

## Problem

Customer churn (losing subscribers) is one of the most expensive problems for subscription-based businesses — acquiring a new customer typically costs far more than retaining an existing one. This project builds a model that flags at-risk customers **before** they leave, so a business can act on it (targeted offers, proactive support, etc.).

## Dataset

- **Source:** [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)
- **Size:** 7,043 customers, 21 features (demographics, account info, subscribed services)
- **Target:** `Churn` (Yes/No) — imbalanced, ~27% of customers churned

## Approach

1. **Data cleaning** — converted `TotalCharges` to numeric, dropped rows with missing values, removed the non-predictive `customerID` column
2. **Encoding** — one-hot encoded 15 categorical features (contract type, internet service, payment method, etc.)
3. **Train/test split** — 80/20, stratified on the target to preserve class balance
4. **Modeling** — trained and compared three classifiers:
   - Logistic Regression (with feature scaling)
   - Random Forest (with `class_weight='balanced'`)
   - XGBoost (with `scale_pos_weight` to handle class imbalance)
5. **Evaluation** — focused on **recall for the churn class**, not just accuracy, since catching at-risk customers matters more than overall accuracy on an imbalanced dataset
6. **Feature importance** — used XGBoost's feature importances to identify the strongest churn drivers
7. **Exploratory visualization** — plotted churn distribution across the top categorical drivers (contract type, internet service, payment method, online security, tech support) to visually confirm and explain the model's findings

## Results

| Model | Accuracy | Churn Recall | Churn Precision | Churn F1 |
|---|---|---|---|---|
| Logistic Regression (scaled) | 0.80 | 0.57 | 0.65 | 0.61 |
| Random Forest (balanced) | 0.79 | 0.50 | 0.63 | 0.56 |
| **XGBoost (balanced)** | 0.74 | **0.78** | 0.51 | 0.61 |

**XGBoost was selected as the final model.** It trades some overall accuracy for a much higher recall on churned customers (78% vs. 50–57%) — in a retention context, missing a customer who's about to leave is costlier than a false alarm, so this trade-off favors the business use case.

## Key Insights

From feature importance analysis and churn-distribution plots, the strongest churn drivers were:

- **Contract type** — customers on month-to-month contracts churn far more than those on one- or two-year contracts
- **Internet service type** — Fiber optic customers show higher churn than DSL or no-internet customers
- **Tenure** — newer customers are more likely to churn than long-tenured ones
- **Add-on services** — customers without Online Security or Tech Support churn more often
- **Payment method** — customers paying by electronic check churn more than those on automatic payment methods

**Business takeaway:** retention efforts should prioritize new, month-to-month, fiber-optic customers without add-on services — this segment carries the highest churn risk.

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression, Random Forest, preprocessing, metrics)
- XGBoost
- Matplotlib, Seaborn

## How to Run

1. Open `Customer_Churn_Prediction.ipynb` in Google Colab or Jupyter
2. Run all cells in order — the dataset is loaded directly from a public URL, no manual download needed
3. Install XGBoost if not already available: `pip install xgboost`

## Possible Next Steps

- Hyperparameter tuning (GridSearchCV / Optuna) for further performance gains
- Threshold tuning to optimize the precision/recall trade-off for a specific business cost model
- Deploy as a simple API (Flask/FastAPI) for real-time churn scoring
