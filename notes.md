Observation 1:

The dataset contains 7043 customers.

5174 customers stayed with the company.

1869 customers left the company.

Approximately 26.5% of customers churned.

The dataset is slightly imbalanced because non-churned customers are significantly higher than churned customers.

Observation 2:

Customers with Month-to-Month contracts have the highest churn rate.

Customers with One-Year contracts churn significantly less.

Customers with Two-Year contracts have the lowest churn rate.

Contract type appears to be a strong predictor of customer churn.

Observation 3:

Customers with lower tenure are more likely to churn.

Customers who stay with the company for a long period are much less likely to leave.

Tenure appears to be a strong predictor of churn.

Observation 4:

Customers with higher monthly charges show a higher tendency to churn.

The median monthly charge for churned customers is noticeably higher than for retained customers.

MonthlyCharges appears to be an important feature for churn prediction.

day2
Model Used:
Logistic Regression

Accuracy:
78.75%

Findings:
The model achieved reasonable performance but struggled to identify all churning customers.

Recall for churn class was 52%, indicating that many churning customers were still missed.

Future improvements include Random Forest and XGBoost models.

Compared Logistic Regression, Random Forest and XGBoost. Logistic Regression achieved the best balance of accuracy (78.7%) and churn recall (52%) on the current dataset and was selected as the baseline model.
