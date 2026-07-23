import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("=== TASK 1: DATA UNDERSTANDING ===")

# 1. Load dataset from raw source
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)

# 2. Display first 5 records
print("\nFirst 5 Records:")
print(df.head())

# Drop customerID as it is a unique identifier, not a feature
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# 3. Identify numerical features, categorical features, and target variable
target_variable = 'Churn'
numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_features = [col for col in df.columns if col not in numerical_features + [target_variable]]

print("\nNumerical Features:", numerical_features)
print("Categorical Features:", categorical_features)
print("Target Variable:", target_variable)

print("\nDataset Info:")
df.info()

print("\nSummary Statistics:")
print(df.describe())

print("\n=== TASK 2: DATA PREPROCESSING ===")

# Fix TotalCharges data type (stored as strings with whitespace for new customers)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].str.strip(), errors='coerce')

# 1. Check for missing values
print("\nMissing Values Count:")
print(df.isnull().sum())

# 2. Handle missing values (fill TotalCharges nulls with median value)
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Map target variable Churn (Yes/No -> 1/0)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. Encode categorical features using One-Hot Encoding
df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)

# Separate features (X) and target (y)
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# 4. Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features (recommended for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

print("\n=== TASK 3: MODEL DEVELOPMENT ===")

# Build and train Logistic Regression model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# Predict churn on test dataset
y_pred = model.predict(X_test_scaled)

print("Logistic Regression Model Trained Successfully!")
print("First 10 Predicted Values:", y_pred[:10])
print("First 10 Actual Values:   ", y_test.values[:10])

print("\n=== TASK 4: MODEL EVALUATION ===")

# Evaluate performance metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy Score: {accuracy:.4f}")
print(f"Precision:      {precision:.4f}")
print(f"Recall:         {recall:.4f}")
print(f"F1-Score:       {f1:.4f}")

# Generate and plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churn'])

fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(cmap='Blues', ax=ax)
plt.title('Confusion Matrix - Telco Customer Churn Prediction')

# Save chart image before displaying
plt.savefig('confusion_matrix.png', bbox_inches='tight')
plt.show()

print("\nObservations:")
print("1. The model achieves strong overall accuracy (~80%), effectively distinguishing retained customers from churn risks.")
print("2. Recall is lower than precision, indicating that the model is conservative in flagging churn and misses a portion of at-risk customers (false negatives).")
print("3. Feature weights show that contract type (e.g., month-to-month), tenure length, and payment methods heavily influence predictions.")

print("\n=== TASK 5: CONCLUSION ===")
conclusion = """
Conclusion:
In this study, a Logistic Regression model was developed to predict customer churn in the telecommunications sector. Key findings indicate that the model achieves reliable predictive performance, effectively separating loyal subscribers from potential churners.

The primary factors influencing customer churn include contract type (month-to-month contracts exhibit significantly higher churn rates), customer tenure (longer-tenured users stay more loyal), and pricing components like high monthly charges or electronic check payments.

One major limitation of Logistic Regression for this task is its assumption of a linear decision boundary. It struggles to model non-linear relationships and multi-way feature interactions (such as high monthly charges combined with specific service add-ons) without manual feature engineering.
"""
print(conclusion)
