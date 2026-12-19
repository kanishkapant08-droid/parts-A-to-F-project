"""Prediction helpers for the refund-risk model (Parts B and F)."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parent.parent

# Cheapest threshold in the Part B cost table (docs/outputs/threshold_output.txt)
RISK_THRESHOLD = 0.2


def load_model(version="v2"):
    """Load models/model_v1.pkl or models/model_v2.pkl (version 'v1' or 'v2')."""
    if version not in ("v1", "v2"):
        raise ValueError("version must be 'v1' or 'v2'")
    return joblib.load(ROOT / "models" / f"model_{version}.pkl")


@lru_cache(maxsize=None)
def _model(version):
    return load_model(version)


@lru_cache(maxsize=1)
def _feature_columns():
    with open(ROOT / "models" / "feature_columns.json") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _segment_map():
    seg = pd.read_csv(ROOT / "data" / "processed" / "customer_segments.csv")
    return dict(zip(seg["customer_id"], seg["segment"]))


def _prepare(df):
    """Cleaned orders (without refund_requested) -> model-ready matrix."""
    df = df.copy()
    df = df.drop(columns=["refund_requested"], errors="ignore")
    df["order_date"] = pd.to_datetime(df["order_date"])

    segments = _segment_map()
    unknown = sorted(set(df["customer_id"]) - set(segments))
    if unknown:
        raise ValueError(f"customer_id not found in customer_segments.csv: {unknown[:5]}")

    feats = build_features(df).reset_index(drop=True)
    seg_values = df["customer_id"].map(segments).reset_index(drop=True)
    cols = _feature_columns()
    for c in cols:
        if c.startswith("segment_"):
            feats[c] = (seg_values == int(c.split("_")[1])).astype(int)
    return feats.reindex(columns=cols, fill_value=0).astype(float)


def _score(df, version):
    return _model(version).predict_proba(_prepare(df))[:, 1]


def predict_one(order_dict, version="v2"):
    """Risk probability (float) for one cleaned order dict."""
    return float(_score(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score a whole CSV of cleaned orders; write and return probabilities and flags."""
    df = pd.read_csv(input_csv)
    probs = _score(df, version)
    out = pd.DataFrame({
        "order_id": df["order_id"] if "order_id" in df.columns else range(len(df)),
        "risk_probability": probs,
        "risk_flag": probs >= RISK_THRESHOLD,
    })
    out.to_csv(output_csv, index=False)
    return out
