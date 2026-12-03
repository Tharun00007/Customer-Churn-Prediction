import pandas as pd

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display first 5 rows
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check dataset columns
print("\nColumn Names:")
print(df.columns.tolist())

# Check dataset size
print("\nDataset Shape:")
print(df.shape)

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Handle missing values
df.dropna(inplace=True)

# Remove unnecessary customer ID column
df.drop("customerID", axis=1, inplace=True)

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Remove rows with missing values
df.dropna(inplace=True)

# Convert categorical columns into numerical values
df = pd.get_dummies(df, drop_first=True, dtype=int)

print("\nEncoded Dataset:")
print(df.head())

print("\nFinal Dataset Shape:")
print(df.shape)

from sklearn.model_selection import train_test_split

# Separate input and target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nData splitting completed successfully!")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create Machine Learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

import pickle

# Save trained model
with open("churn_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save feature columns
with open("model_columns.pkl", "wb") as file:
    pickle.dump(X.columns.tolist(), file)

print("\nModel saved successfully!")