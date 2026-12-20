"""Appends the timing table and the batch-versus-real-time reasoning to docs/api_log.md."""
from pathlib import Path

t = Path("docs/outputs/timing_output.txt").read_text(encoding="utf-8").strip()
F = "`" * 3
text = f"""
## Batch versus real-time prediction

Measured with src/time_predictions.py (docs/outputs/timing_output.txt), after one warm-up call:

{F}
{t}
{F}

Use cases in this project:

- **Batch (predict_batch):** the nightly list of orders to check proactively. All of the day's delivered orders are scored in one call (about 0.009 ms per order), and the orders at or above RISK_THRESHOLD go on a review list before customers complain; nobody is waiting for the answer.
- **Real time (predict_one, /predict-risk):** a live chat or call where an agent or the Part E agent needs the risk of one specific order right now. It costs about 13 ms per order, which is fast enough for a conversation, but too slow to run over every order one by one.
- **Why:** batch amortises the feature building and model loading over thousands of rows; real time pays that cost on every call but returns an answer immediately for one record.
- Both modes use the same code path, so they return identical probabilities (maximum difference 0.0 in memory).
"""
with open("docs/api_log.md", "a", encoding="utf-8") as f:
    f.write(text)
print("appended")