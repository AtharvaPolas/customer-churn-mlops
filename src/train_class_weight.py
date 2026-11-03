import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)


# Load training and validation data
train_data = pd.read_csv("data/processed/train_v2.csv")
val_data = pd.read_csv("data/processed/validation.csv")

X_train = train_data.drop(columns=["Churn"])
y_train = train_data["Churn"]

X_val = val_data.drop(columns=["Churn"])
y_val = val_data["Churn"]


# Identify feature types
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]


# Preprocessing pipelines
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


# Define models
models = {
    "Baseline Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
}


# Train and evaluate
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)

    y_prob = pipeline.predict_proba(X_val)[:, 1]

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy:", accuracy_score(y_val, y_pred))

    print(
        "Precision:",
        precision_score(y_val, y_pred, pos_label="Yes")
    )

    print(
        "Recall:",
        recall_score(y_val, y_pred, pos_label="Yes")
    )

    print(
        "F1-score:",
        f1_score(y_val, y_pred, pos_label="Yes")
    )

    print(
        "ROC-AUC:",
        roc_auc_score(
            (y_val == "Yes").astype(int),
            y_prob
        )
    )

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))