"""Agent tools (Part E): order lookup, delay compensation, refund risk and policy search."""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv(ROOT / "data" / "processed" / "orders_clean.csv").set_index("order_id", drop=False)


def _lookup(order_id):
    """Return (row, None) for a valid known order, or (None, error_dict)."""
    oid = str(order_id).strip()
    if not ORDER_ID_RE.match(oid):
        return None, {"error": f"Malformed order ID '{oid}': expected ORD followed by exactly six digits."}
    df = _orders()
    if oid not in df.index:
        return None, {"error": f"Order {oid} was not found."}
    return df.loc[oid], None


def get_order_details(order_id):
    """Look up an order in orders_clean.csv.
    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level, or {"error": ...} for a malformed or unknown ID."""
    row, err = _lookup(order_id)
    if err:
        return err
    return {
        "order_id": row["order_id"],
        "city": row["city"],
        "payment_mode": row["payment_mode"],
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": row["membership_level"],
    }


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay of 60+ minutes gives INR 100, 30+ minutes gives INR 50, else INR 0.
    Returns delay_min, compensation_inr and policy_id, or {"error": ...}."""
    row, err = _lookup(order_id)
    if err:
        return err
    delay = int(row["actual_delivery_min"] - row["promised_eta_min"])
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": row["order_id"], "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Score the order with models/model_v2.pkl (features built by the Part A functions).
    Returns risk_probability, threshold and is_high_risk (probability at or above RISK_THRESHOLD)."""
    from src.predict import RISK_THRESHOLD, predict_one

    row, err = _lookup(order_id)
    if err:
        return err
    order = row.drop(labels=["refund_requested"], errors="ignore").to_dict()
    prob = predict_one(order)
    return {"order_id": row["order_id"], "risk_probability": round(prob, 4),
            "threshold": RISK_THRESHOLD, "is_high_risk": bool(prob >= RISK_THRESHOLD)}


def search_policy(query):
    """Retrieve the top-3 policy chunks for a question. Returns {"results": [{id, text, score}, ...]}."""
    from src.rag import retrieve

    if not str(query).strip():
        return {"error": "Empty query."}
    return {"results": retrieve(query, k=3)}