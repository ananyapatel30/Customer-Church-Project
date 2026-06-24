import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Clean
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df = df.drop("customerID", axis=1)

# Target
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Features
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Encoding
X = pd.get_dummies(X, drop_first=True)
X = X.astype(int)

# Save columns
feature_columns = list(X.columns)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# SMOTE
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

# Train model
model = LogisticRegression(max_iter=5000)

model.fit(
    X_train_smote,
    y_train_smote
)

# Predict
y_pred = model.predict(X_test)

# Metrics
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred))
}

# Save model
joblib.dump(
    model,
    "models/churn_model.pkl"
)

# Save columns
with open(
    "models/feature_columns.json",
    "w"
) as f:
    json.dump(
        feature_columns,
        f
    )

# Save metrics
with open(
    "models/model_metrics.json",
    "w"
) as f:
    json.dump(
        metrics,
        f,
        indent=4
    )

print("Model Saved Successfully!")
print(metrics)