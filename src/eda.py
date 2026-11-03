import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# Display first 5 records
print("First 5 rows:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Churn percentage
print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Investigate TotalCharges
print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

# Convert TotalCharges into numeric format
df["TotalCharges_numeric"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Count invalid values
print("\nInvalid TotalCharges values:")
print(df["TotalCharges_numeric"].isnull().sum())

# Display affected records
print("\nRecords with invalid TotalCharges:")
print(
    df[df["TotalCharges_numeric"].isnull()][
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]
    ]
)

# Churn distribution visualization
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("data/processed/churn_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("data/processed/churn_by_contract.png")
plt.close()

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="tenure")

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.savefig("data/processed/churn_by_tenure.png")
plt.close()