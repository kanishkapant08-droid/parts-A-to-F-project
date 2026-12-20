"""Part F: time predict_one (100 calls) versus predict_batch (all 4,000 orders) and check they agree."""
import time

import numpy as np
import pandas as pd

from src.predict import predict_batch, predict_one

orders = pd.read_csv("data/processed/orders_clean.csv")
records = orders.drop(columns=["refund_requested"]).to_dict("records")
n = len(orders)
assert n == 4000, n

predict_one(records[0])  # warm-up so model loading is not counted
t = time.perf_counter()
for r in records[:100]:
    predict_one(r)
one_avg_ms = (time.perf_counter() - t) * 1000 / 100

orders.drop(columns=["refund_requested"]).to_csv("data/processed/batch_input.csv", index=False)
t = time.perf_counter()
out = predict_batch("data/processed/batch_input.csv", "data/processed/batch_predictions.csv")
batch_total_s = time.perf_counter() - t
batch_per_ms = batch_total_s * 1000 / n

probs_one = np.array([predict_one(r) for r in records[:20]])
probs_batch = out["risk_probability"].to_numpy()[:20]
diff = float(np.abs(probs_one - probs_batch).max())
reread = pd.read_csv("data/processed/batch_predictions.csv")["risk_probability"].to_numpy()[:20]
diff_csv = float(np.abs(reread - probs_batch).max())

print("| Mode | Calls | Total time | Time per order |")
print("|---|---|---|---|")
print(f"| predict_one (average of 100 calls) | 100 | {one_avg_ms * 100 / 1000:.3f} s | {one_avg_ms:.3f} ms |")
print(f"| predict_batch (all {n} orders, one call) | 1 | {batch_total_s:.3f} s | {batch_per_ms:.3f} ms |")
print(f"\nAverage predict_one time over 100 calls: {one_avg_ms:.3f} ms")
print(f"predict_batch total time for {n} orders: {batch_total_s:.3f} s")
print(f"Max abs difference, predict_one vs predict_batch (20 orders, in memory): {diff:.2e}")
print(f"Max abs difference after the CSV round trip (20 orders): {diff_csv:.2e}")
print("Agree within 1e-9 in memory:", diff < 1e-9, "| within 1e-6 through CSV:", diff_csv < 1e-6)
print(f"Flagged as high risk at RISK_THRESHOLD: {int(out['risk_flag'].sum())} of {n}")