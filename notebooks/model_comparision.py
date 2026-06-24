import pandas as pd

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove missing values
df = df.dropna()

# Remove customerID
df = df.drop("customerID", axis=1)

# Convert target variable
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# =========================
# FEATURES & TARGET
# =========================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Convert categorical columns
X = pd.get_dummies(X, drop_first=True)

# Convert bool to int
X = X.astype(int)

# =========================
# TRAIN TEST SPLIT
# =========================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# =========================
# LOGISTIC REGRESSION
# =========================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

lr_model = LogisticRegression(max_iter=5000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

print("\n===== LOGISTIC REGRESSION =====")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

# =========================
# RANDOM FOREST
# =========================

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\n===== RANDOM FOREST =====")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# =========================
# XGBOOST
# =========================

from xgboost import XGBClassifier

xgb_model = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

print("\n===== XGBOOST =====")
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print(classification_report(y_test, xgb_pred))

# =========================
# SMOTE
# =========================

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\n===== SMOTE CHECK =====")
print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

# =========================
# LOGISTIC REGRESSION + SMOTE
# =========================

lr_smote = LogisticRegression(max_iter=5000)

lr_smote.fit(X_train_smote, y_train_smote)

lr_smote_pred = lr_smote.predict(X_test)

print("\n===== LOGISTIC REGRESSION + SMOTE =====")
print("Accuracy:", accuracy_score(y_test, lr_smote_pred))
print(classification_report(y_test, lr_smote_pred))