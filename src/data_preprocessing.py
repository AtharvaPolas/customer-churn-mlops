import pandas as pd


def load_data():
    # Load original dataset
    df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

    print("Original dataset shape:", df.shape)

    # Remove unnecessary spaces
    df.columns = df.columns.str.strip()

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    # Check missing values
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Fill missing TotalCharges with 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Remove customerID because it is not useful
    # as a predictive feature
    df = df.drop(columns=["customerID"])

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nCleaned dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    df = load_data()

    # Save cleaned dataset
    df.to_csv(
        "data/processed/cleaned_data.csv",
        index=False
    )

    print("\nData cleaning completed!")