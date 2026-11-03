import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    make_scorer
)


# 1. Load datasets
train_data = pd.read_csv("data/processed/train_v2.csv")
val_data = pd.read_csv("data/processed/validation.csv")

X_train = train_data.drop(columns=["Churn"])
y_train = train_data["Churn"]

X_val = val_data.drop(columns=["Churn"])
y_val = val_data["Churn"]


# 2. Identify feature types
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]


# 3. Preprocessing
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


# 4. Create model pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])


# 5. Define hyperparameter combinations
param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]
}


# 6. Grid Search with 5-fold cross-validation
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring=make_scorer(f1_score, pos_label="Yes"),
    n_jobs=-1,
    verbose=1
)


# 7. Train
print("Starting hyperparameter tuning...")

grid_search.fit(X_train, y_train)


# 8. Display best parameters
print("\nBEST PARAMETERS")
print(grid_search.best_params_)

print("\nBEST CROSS-VALIDATION F1:")
print(grid_search.best_score_)


# 9. Evaluate on validation data
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_val)
y_prob = best_model.predict_proba(X_val)[:, 1]

print("\nVALIDATION RESULTS")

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

import joblib

joblib.dump(
    grid_search.best_estimator_,
    "models/best_model_tuned.pkl"
)

print("\nTuned model saved successfully!")