# Default of Credit Card Clients: Classification Analysis

This repository contains a comprehensive machine learning workflow to predict the likelihood of credit card default using the [UCI Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). The project focuses on handling class imbalance, feature engineering, and comparing multiple classification algorithms.

## Project Overview
The primary goal is to develop a robust model that can identify customers at risk of defaulting on their next month's payment. The analysis moves from raw data exploration to deploying advanced boosting techniques like LightGBM.

### Key Features
* **Data Preprocessing:** Automated column renaming, categorical encoding (One-Hot), and handling missing-value edge cases.
* **Feature Engineering:** Creation of domain-specific metrics:
    * `utilization_1`: Ratio of bill amount to credit limit.
    * `pay_ratio1`: Ratio of payment amount to previous bill.
* **Class Imbalance Mitigation:** Applied **SMOTE** (Synthetic Minority Over-sampling Technique) to the training set to address the 22% minority class frequency.
* **Model Comparison:** Evaluated performance across three distinct architectures:
    * Logistic Regression (Baseline)
    * Random Forest (Non-linear ensemble)
    * LightGBM (Gradient Boosting)

## Technical Stack
* **Language:** Python
* **Environment:** Google Colab / Jupyter Notebook
* **Libraries:** * `scikit-learn` (Modeling, Scaling, Metrics)
    * `imbalanced-learn` (SMOTE)
    * `LightGBM` (Boosting framework)
    * `pandas`/`numpy` (Data manipulation)
    * `seaborn`/`matplotlib` (Visualization)

## Results & Insights
The models were evaluated using **Stratified K-Fold Cross-Validation** and tested on an unseen hold-out set.

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 73.48% | 0.4238 | 0.5535 | 0.4801 |
| **Random Forest** | 79.06% | 0.5288 | 0.4892 | 0.5082 |
| **LightGBM** | 80.66% | 0.5831 | 0.4405 | 0.5019 |

> [!IMPORTANT]
> While **LightGBM** achieved the highest accuracy and precision, **Random Forest** provided the best overall F1-score in this specific iteration, highlighting the trade-off between false positives and false negatives in credit risk assessment.

## How to Use
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Siyapze/Default-of-Credit-Card-Clients---Classification-Analysis.git](https://github.com/Siyapze/Default-of-Credit-Card-Clients---Classification-Analysis.git)
