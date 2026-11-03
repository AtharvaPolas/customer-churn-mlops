import pandas as pd
from sklearn.model_selection import train_test_split


# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_data.csv")

print("Dataset shape:", df.shape)


# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]


# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Combine features and target for saving
train_data = X_train.copy()
train_data["Churn"] = y_train

test_data = X_test.copy()
test_data["Churn"] = y_test


# Save datasets
train_data.to_csv(
    "data/processed/train.csv",
    index=False
)

test_data.to_csv(
    "data/processed/test.csv",
    index=False
)


# Display results
print("\nTraining dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)

print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting churn distribution:")
print(y_test.value_counts(normalize=True) * 100)

print("\nTrain-test splitting completed!")