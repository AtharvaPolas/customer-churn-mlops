
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

print("Loading tuned model...")

# Load the saved model
model = joblib.load("models/best_model_tuned.pkl")

# Load validation data
validation_data = pd.read_csv("data/processed/validation.csv")

X_val = validation_data.drop(columns=["Churn"])
y_val = validation_data["Churn"]

# Generate predictions
y_pred = model.predict(X_val)

# Get probability of churn (Yes)
yes_index = list(model.named_steps["classifier"].classes_).index("Yes")
y_prob = model.predict_proba(X_val)[:, yes_index]

# Calculate evaluation metrics
metrics = {
    "accuracy": accuracy_score(y_val, y_pred),
    "precision": precision_score(y_val, y_pred, pos_label="Yes"),
    "recall": recall_score(y_val, y_pred, pos_label="Yes"),
    "f1_score": f1_score(y_val, y_pred, pos_label="Yes"),
    "roc_auc": roc_auc_score(
        (y_val == "Yes").astype(int),
        y_prob
    )
}

# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Customer-Churn-Prediction")

# Log experiment
with mlflow.start_run(run_name="Tuned Logistic Regression"):

    mlflow.log_param("algorithm", "Logistic Regression")
    mlflow.log_param("C", 0.01)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("threshold", 0.50)

    mlflow.log_metrics(metrics)

    # Log trained model
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )

    print("\nTUNED MODEL METRICS")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

print("\nTuned model successfully logged in MLflow!")
