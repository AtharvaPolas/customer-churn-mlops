
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("Loading tuned model...")

# Load the tuned model
model = joblib.load("models/best_model_tuned.pkl")

# Load the original untouched test dataset
test_data = pd.read_csv("data/processed/test.csv")

X_test = test_data.drop(columns=["Churn"])
y_test = test_data["Churn"]

# Generate predictions
y_pred = model.predict(X_test)

# Get probability of churn (Yes)
yes_index = list(model.named_steps["classifier"].classes_).index("Yes")
y_prob = model.predict_proba(X_test)[:, yes_index]

# Calculate metrics
print("\nFINAL TEST RESULTS")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label="Yes"))
print("Recall:", recall_score(y_test, y_pred, pos_label="Yes"))
print("F1-score:", f1_score(y_test, y_pred, pos_label="Yes"))
print("ROC-AUC:", roc_auc_score((y_test == "Yes").astype(int), y_prob))

# Confusion matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred, labels=["No", "Yes"]))

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))
