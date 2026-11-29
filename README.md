# Telco Customer Churn Analysis and Prediction

An end-to-end data analysis and machine learning project built on the **Telco Customer Churn Dataset** (`7,043` customer records across `21` features) to identify churn drivers, segment customers, predict churn risk, and propose retention strategies.

---

## Problem Statement

Telecommunications companies face significant revenue loss when customers cancel their subscriptions (**customer churn**), as acquiring a new customer costs considerably more than retaining an existing one. Without clear visibility into *why* customers leave or *which* high-value segments are most vulnerable, retention efforts remain reactive and inefficient.

The goal of this project is to analyze historical customer data from a telecom provider (`Telco_Customer_Churn_Dataset  (1).csv`) to uncover key churn drivers across demographics, contracts, billing, and tenure; group customers into actionable segments; build a predictive model to flag at-risk customers; and propose data-backed retention strategies to reduce churn and protect customer lifetime value (LTV).

---

## Project Overview

- **Objective:** Analyze customer churn patterns in a telecommunications dataset, build a predictive classification model, estimate customer value, and recommend actionable retention measures.
- **Dataset:** `Telco_Customer_Churn_Dataset.csv` (`7,043` rows, `21` columns, `0` duplicate records).
- **Tech Stack:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn.

---

## Dataset

- **File Name:** `Telco_Customer_Churn_Dataset.csv`
- **Size:** `7,043` rows and `21` columns (`0` duplicate rows).
- **Target Variable:** `Churn` (`Yes` / `No`), with an overall churn rate of `26.54%` (`1,869` churned customers).
- **Data Quality Note:** `Totalcharges` contains `11` blank entries corresponding to customers with `Tenure == 0`, which are converted to numeric and imputed with `0.0` during preprocessing.
- **Key Feature Groups (`21` Columns):**
  - **Customer & Demographics:** `Customerid`, `Gender`, `Seniorcitizen`, `Partner`, `Dependents`
  - **Account & Tenure:** `Tenure` (in months), `Contract` (`Month-to-month`, `One year`, `Two year`), `Paperlessbilling`, `Paymentmethod`
  - **Subscribed Services:** `Phoneservice`, `Multiplelines`, `Internetservice`, `Onlinesecurity`, `Onlinebackup`, `Deviceprotection`, `Techsupport`, `Streamingtv`, `Streamingmovies`
  - **Billing & Target:** `Monthlycharges`, `Totalcharges`, `Churn`

---

## Tools and Technology

- **Programming Language:** Python
- **Data Manipulation & Preprocessing:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`StandardScaler`, `LogisticRegression`, `train_test_split`, and evaluation metrics)

---
## Key Insights

- **Overall Churn & Tenure Gap:** Out of `7,043` customers, `26.54%` (`1,869`) churned. Churned customers stay for an average of `17.98` months compared to `37.57` months for retained customers, showing that early-tenure retention is critical.
- **Contract Lock-In Effect:** **Month-to-month** contracts experience a `42.71%` churn rate, rising to `51.35%` among new (`0-12m`) month-to-month customers—whereas **One-year** (`11.27%`) and **Two-year** (`2.83%`) contracts have drastically lower churn.
- **Payment Method & Demographics:** **Electronic check** users show the highest churn (`45.29%`) compared to automated payments (`15.24%` for credit card and `16.71%` for bank transfer). **Senior citizens** also churn at a higher rate (`41.68%` vs. `23.61%` for non-seniors).
- **Model Performance & Key Drivers:** The **Logistic Regression** model achieves `80.70%` accuracy and `0.8419` ROC-AUC (`65.94%` precision, `56.42%` recall, `60.81%` F1-score). Longer `Tenure` and multi-year contracts reduce churn risk, while `Fiber optic` service and higher monthly billing are associated with higher churn likelihood.
- **LTV & High-Value Revenue at Risk:** Retained customers generate a higher average realized LTV (`$2,549.91`) than churned customers (`$1,531.80`). Among active customers in the top `25%` of monthly charges (`>= $89.85`), `229` high-value customers have a predicted churn probability `>= 0.45`, representing `$22,382.35` in monthly recurring revenue at risk.

---

## Repository Structure

```text
├── Telco_Customer_Churn_Dataset.csv
├── Task_1_Data_Cleaning_and_Preprocessing.py
├── Task_2_Exploratory_Data_Analysis.py
├── Task_3_Customer_Segmentation.py
├── Task_4_Churn_Prediction_Model.py
├── Task_5_Customer_Retention_Strategies.py
└── Task_6_Visualizations.py

Step-by-Step Process & Methodology
Task 1: Data Cleaning and Preprocessing (Task_1_Data_Cleaning_and_Preprocessing.py)
Load & Deduplicate: Loaded the raw CSV dataset and verified 0 duplicate rows.

Handle Missing Values: Converted Totalcharges from string to numeric (errors="coerce"), identifying 11 blank entries (all corresponding to customers with Tenure == 0) and imputing them with 0.0.

Target & Feature Encoding: Mapped Churn (Yes -> 1, No -> 0) and applied One-Hot Encoding (drop_first=True) to categorical variables.

Feature Scaling: Standardized continuous numerical columns (Tenure, Monthlycharges, Totalcharges) using StandardScaler.

Export Outputs: Saved task1_cleaned_telco_data.csv and task1_preprocessed_encoded_data.csv.

Task 2: Exploratory Data Analysis (Task_2_Exploratory_Data_Analysis.py)
Overall Churn Rate: Computed the overall churn rate (26.54%, or 1,869 churned out of 7,043 customers).

Demographic & Billing Breakdown: Analyzed churn rates across demographics (Gender, Seniorcitizen, Partner, Dependents), Contract types, and Paymentmethod categories.

Tenure Analysis: Compared tenure distributions (mean, median, min, max, std) between churned and retained customers.

Visualization: Generated a 4-panel overview chart (task2_eda_overview.png) covering churn distribution, contract churn, payment method churn, and tenure histograms.

Task 3: Customer Segmentation (Task_3_Customer_Segmentation.py)
Tenure & Charge Bucketing: Grouped customers into tenure cohorts (0-12m (New), 13-24m (Growing), 25-48m (Established), 49m+ (Loyal)) and monthly charge terciles (Low Charge, Medium Charge, High Charge).

Cross-Segment Churn Analysis: Aggregated customer counts, churned counts, churn rates (%), and average monthly charges across Tenure_Group × Contract and Tenure_Group × Charge_Tier.

Visualization: Exported heatmaps (task3_segmentation_heatmaps.png) highlighting high-risk segments.

Task 4: Churn Prediction Model (Task_4_Churn_Prediction_Model.py)
Train-Test Split: Split encoded features (X) and binary target (y) using an 80/20 stratified split (random_state=42).

Model Training: Fitted a scaled Logistic Regression classifier (max_iter=1000).

Model Evaluation: Evaluated performance using Accuracy (80.70%), Precision (65.94%), Recall (56.42%), F1-Score (60.81%), ROC-AUC (0.8419), and a full classification report.

Feature Drivers & Visualization: Extracted standardized model coefficients and odds ratios, and saved task4_model_evaluation.png (confusion matrix + top positive/negative drivers).

Task 5: Customer Retention Strategies & LTV (Task_5_Customer_Retention_Strategies.py)
Churn Scoring & Realized LTV: Scored churn probabilities across all customers and evaluated realized lifetime value (Totalcharges) by churn status.

High-Value At-Risk Identification: Filtered active customers (Churn == "No") in the top 25% of monthly charges (>= 75th percentile) with elevated predicted churn probability (>= 0.45), exporting task5_high_value_at_risk_customers.csv.

Retention Actions: Recommended targeted onboarding and contract-upgrade incentives for early-tenure month-to-month users, auto-pay adoption perks for electronic check users, and add-on service bundles for fiber optic customers.

Task 6: Deeper Visualizations (Task_6_Visualizations.py)
Box & Split Violin Plots: Created task6_box_violin_plots.png to compare Monthlycharges across churn status and Tenure distributions across contract types split by churn.

Pair Plot: Sampled 1,500 records to generate task6_pairplot_numeric.png across Tenure, Monthlycharges, and Totalcharges colored by Churn.

Results
Segmentation & Churn Patterns: Early-tenure (0-12m) month-to-month customers show a 51.35% churn rate, and high-charge 0-12m customers reach 73.74% churn, whereas multi-year contracts maintain churn rates below 13% across all tenure bands.

Predictive Model Performance: On the held-out test set (1,409 records), the Logistic Regression baseline model achieved 80.70% accuracy, 65.94% precision, 56.42% recall, 60.81% F1-score, and 0.8419 ROC-AUC.

Retention Targeting Output: Task 5 identified 229 active high-value customers (Monthlycharges >= $89.85) with elevated churn risk (Churn_Probability >= 0.45), accounting for $22,382.35 in monthly revenue and exported to task5_high_value_at_risk_customers.csv.

Conclusion
Customer churn in this telecom dataset is heavily concentrated among newer customers on flexible month-to-month contracts, electronic check payers, and higher-billing cohorts. Combining tenure- and charge-based segmentation with a transparent Logistic Regression churn model enables the business to prioritize retention outreach on high-value customers at greatest risk of leaving early, helping protect recurring revenue and long-term customer lifetime value.

Future Work
Model Experimentation & Tuning: Compare Logistic Regression against tree-based and ensemble models (such as Random Forest, Gradient Boosting, or XGBoost) and tune classification probability thresholds to improve recall for at-risk churners.

Feature Engineering: Add interaction terms (e.g., tenure-to-contract ratios, add-on service counts, or average revenue per tenure month) to capture non-linear churn behavior.

Interactive Dashboard & Deployment: Build an interactive BI dashboard (e.g., Power BI or Streamlit) to track churn KPIs, segment risk, and high-value at-risk watchlists in real time.

How to Run
Install the required libraries:

Bash
pip install pandas numpy matplotlib seaborn scikit-learn
Place Telco_Customer_Churn_Dataset.csv in the same directory as the task scripts.

Run any individual task script directly:

Bash
python Task_1_Data_Cleaning_and_Preprocessing.py
python Task_2_Exploratory_Data_Analysis.py
python Task_3_Customer_Segmentation.py
python Task_4_Churn_Prediction_Model.py
python Task_5_Customer_Retention_Strategies.py
python Task_6_Visualizations.py
