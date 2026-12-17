
import pandas as pd


def read_orders(path):
    """Read the orders CSV file."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the tickets CSV file."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a basic audit of the orders dataset."""
    audit = {
        "shape": df.shape,
        "data_types": df.dtypes,
        "missing_values": df.isnull().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "numeric_summary": df.describe()
    }

    return audit


def clean_orders(df):
    """Clean the orders dataset."""
    df = df.copy()

    # Remove exact duplicate rows
    df = df.drop_duplicates(keep="first")

    # Convert order_date to datetime
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        format="%d-%m-%Y"
    )

    # Fill missing values with column medians
    df["restaurant_rating"] = df["restaurant_rating"].fillna(
        df["restaurant_rating"].median()
    )

    df["customer_age"] = df["customer_age"].fillna(
        df["customer_age"].median()
    )

    # Flag high-value orders using the IQR rule
    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    upper_limit = q3 + 1.5 * iqr
    lower_limit = q1 - 1.5 * iqr

    df["is_high_value_order"] = (
        (df["order_value_inr"] < lower_limit) |
        (df["order_value_inr"] > upper_limit)
    )

    return df
