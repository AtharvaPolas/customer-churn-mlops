import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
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


# 4. Train balanced Logistic Regression
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)


# 5. Get churn probabilities
y_prob = model.predict_proba(X_val)[:, 1]


# 6. Test different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

print("\nTHRESHOLD COMPARISON")
print("-" * 75)

for threshold in thresholds:

    y_pred = [
        "Yes" if probability >= threshold else "No"
        for probability in y_prob
    ]

    precision = precision_score(
        y_val, y_pred, pos_label="Yes"
    )

    recall = recall_score(
        y_val, y_pred, pos_label="Yes"
    )

    f1 = f1_score(
        y_val, y_pred, pos_label="Yes"
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred, labels=["No", "Yes"]
    ).ravel()

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")