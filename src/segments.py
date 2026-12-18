
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def build_customer_table(df):
    """Create one row per customer with customer-level metrics."""

    customer_table = (
        df.groupby("customer_id", as_index=False)
        .agg(
            orders_last_90d=("orders_last_90d", "first"),
            avg_order_value_inr=("avg_order_value_inr", "first"),
            customer_tenure_days=("customer_tenure_days", "first")
        )
    )

    return customer_table


def evaluate_clusters(customer_table):
    """Evaluate KMeans for different cluster counts."""

    columns = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    scaler = StandardScaler()
    X = scaler.fit_transform(customer_table[columns])

    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X, labels)
        })

    return pd.DataFrame(results)


def fit_segments(customer_table):
    """Fit the final three-cluster model and save it."""

    columns = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    scaler = StandardScaler()
    X = scaler.fit_transform(customer_table[columns])

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    customer_table = customer_table.copy()
    customer_table["segment"] = model.fit_predict(X)

    joblib.dump(
        {"scaler": scaler, "model": model},
        "models/segmenter.pkl"
    )

    return customer_table
