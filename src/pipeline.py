"""Rebuild every processed data file from the raw orders: clean -> features -> segments -> model table.
Run: python -m src.pipeline            (writes the files)
     python -m src.pipeline --check    (rebuilds in memory and compares with the committed files, writes nothing)"""
import sys

import pandas as pd

from src.data import clean_orders, read_orders
from src.features import build_features
from src.segments import build_customer_table, fit_segments

SEGMENT_NAMES = {0: "New Customers", 1: "Loyal Budget Customers", 2: "Premium Customers"}
FILES = {
    "clean": "data/processed/orders_clean.csv",
    "features": "data/processed/orders_features.csv",
    "model": "data/processed/orders_model.csv",
    "segments": "data/processed/customer_segments.csv",
}


def build_all():
    clean = clean_orders(read_orders("data/raw/orders.csv"))
    feats = build_features(clean)
    seg_tbl = fit_segments(build_customer_table(feats))
    seg_tbl["segment_name"] = seg_tbl["segment"].map(SEGMENT_NAMES)
    segments = seg_tbl.reset_index(drop=True) if "customer_id" in seg_tbl.columns else seg_tbl.reset_index()
    model = feats.merge(segments[["customer_id", "segment", "segment_name"]], on="customer_id", how="left")
    return {"clean": clean, "features": feats, "model": model, "segments": segments}


def compare(name, new):
    old = pd.read_csv(FILES[name])
    new = pd.read_csv(pd.io.common.StringIO(new.to_csv(index=False)))
    if list(old.columns) != list(new.columns):
        return f"{name}: COLUMNS DIFFER\n  committed: {list(old.columns)[:6]} ...\n  rebuilt:   {list(new.columns)[:6]} ..."
    if old.shape != new.shape:
        return f"{name}: SHAPE DIFFERS committed {old.shape} vs rebuilt {new.shape}"
    same = (old.sort_values(old.columns[0]).reset_index(drop=True)
            .equals(new.sort_values(new.columns[0]).reset_index(drop=True)))
    return f"{name}: {'identical' if same else 'VALUES DIFFER'} {old.shape}"


if __name__ == "__main__":
    out = build_all()
    if "--check" in sys.argv:
        for k in FILES:
            print(compare(k, out[k]))
    else:
        for k, path in FILES.items():
            out[k].to_csv(path, index=False)
            print("wrote", path, out[k].shape)
            