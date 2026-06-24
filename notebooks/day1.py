import pandas as pd

# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove rows with missing values
df = df.dropna()

# Remove customerID column
df = df.drop("customerID", axis=1)

# Convert target column to numbers
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Create features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Convert categorical columns into numeric columns
X = pd.get_dummies(X, drop_first=True)

# Convert boolean columns to integers
X = X.astype(int)

# Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Logistic Regression Model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Predictions
y_pred = model.predict(X_test)

print("\nFirst 20 Predictions:")
print(y_pred[:20])

# Accuracy
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
from sklearn.metrics import classification_report

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)