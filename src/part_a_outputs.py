"""Regenerates the Part A audit and EDA numbers. Run: python -m src.part_a_outputs"""
import pandas as pd

from src.data import audit_orders, read_orders

OUT = "docs/outputs/"
raw = read_orders("data/raw/orders.csv")
clean = pd.read_csv("data/processed/orders_clean.csv")

# ---- audit of the raw orders (docs/data_audit.md)
res = audit_orders(raw)
lines = ["== audit_orders(raw) =="]
if isinstance(res, dict):
    for k, v in res.items():
        lines += [f"-- {k}", str(v)]
else:
    lines.append(str(res))
open(OUT + "part_a_audit_output.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")

# ---- EDA on the cleaned orders (docs/eda_findings.md)
cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
e = ["== (a) five-number summary =="]
for c in cols:
    q = clean[c].quantile([0, .25, .5, .75, 1]).round(2).tolist()
    e.append(f"{c}: min {q[0]}, Q1 {q[1]}, median {q[2]}, Q3 {q[3]}, max {q[4]}, skew {clean[c].skew():.3f}")
e.append("\n== (b) outliers by the 1.5 x IQR rule ==")
for c in cols:
    q1, q3 = clean[c].quantile(.25), clean[c].quantile(.75)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n = int(((clean[c] < lo) | (clean[c] > hi)).sum())
    e.append(f"{c}: lower fence {lo:.2f}, upper fence {hi:.2f}, outliers {n}")
e.append("\n== (c) correlation with refund_requested (sorted by absolute value) ==")
num = clean.select_dtypes("number").drop(columns=["refund_requested"])
corr = num.corrwith(clean["refund_requested"])
for k in corr.abs().sort_values(ascending=False).index:
    e.append(f"{k}: {corr[k]:.4f}")
e.append("\n== (d) refund rate (%) by group ==")
tier = clean["city_tier"] if "city_tier" in clean else clean["city"].isin(
    ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai"]).map({True: "Metro", False: "Tier-2"})
for name, key in [("city_tier", tier), ("payment_mode", clean["payment_mode"]), ("weather", clean["weather"])]:
    e.append(f"-- {name}")
    e.append((clean.groupby(key)["refund_requested"].mean() * 100).round(3).to_string())
open(OUT + "part_a_eda_output.txt", "w", encoding="utf-8").write("\n".join(e) + "\n")
print("written docs/outputs/part_a_audit_output.txt and part_a_eda_output.txt")