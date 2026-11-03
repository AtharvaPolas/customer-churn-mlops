import pandas as pd

from sklearn.model_selection import train_test_split


# Load existing training data
train_data = pd.read_csv("data/processed/train.csv")


# Separate features and target
X = train_data.drop(columns=["Churn"])
y = train_data["Churn"]


# Split into training and validation datasets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Save datasets
train_split = X_train.copy()
train_split["Churn"] = y_train

validation_split = X_val.copy()
validation_split["Churn"] = y_val


train_split.to_csv(
    "data/processed/train_v2.csv",
    index=False
)

validation_split.to_csv(
    "data/processed/validation.csv",
    index=False
)


print("Training shape:", train_split.shape)
print("Validation shape:", validation_split.shape)

print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True))

print("\nValidation churn distribution:")
print(y_val.value_counts(normalize=True))