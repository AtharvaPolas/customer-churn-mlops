
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# 1. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Customer-Churn-Prediction")


# 2. Load datasets
train_data = pd.read_csv("data/processed/train.csv")
test_data = pd.read_csv("data/processed/test.csv")

X_train = train_data.drop(columns=["Churn"])
y_train = train_data["Churn"]

X_test = test_data.drop(columns=["Churn"])
y_test = test_data["Churn"]


# 3. Identify feature types
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]


# 4. Create preprocessing pipeline
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# 5. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}


# 6. Train and track experiments
results = []
trained_models = {}

for model_name, model in models.items():

    with mlflow.start_run(run_name=model_name):

        print("\nTraining:", model_name)

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, pos_label="Yes"
            ),
            "recall": recall_score(
                y_test, y_pred, pos_label="Yes"
            ),
            "f1_score": f1_score(
                y_test, y_pred, pos_label="Yes"
            ),
            "roc_auc": roc_auc_score(
                (y_test == "Yes").astype(int),
                y_prob
            )
        }

        # Log model parameters
        mlflow.log_param("model_type", model_name)

        if model_name == "Logistic Regression":
            mlflow.log_param("max_iter", 1000)

        else:
            mlflow.log_param("n_estimators", 200)
            mlflow.log_param("random_state", 42)

        # Log evaluation metrics
        mlflow.log_metrics(metrics)

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
            ]
        )

        print("Metrics:", metrics)

        results.append({
            "Model": model_name,
            **metrics
        })

        trained_models[model_name] = pipeline


# 7. Compare models
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# 8. Select best model using ROC-AUC
best_model_name = results_df.loc[
    results_df["roc_auc"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

joblib.dump(best_model, "models/best_model.pkl")

print("\nBest model:", best_model_name)
print("Best model saved successfully!")
print("MLflow experiments logged successfully!")
