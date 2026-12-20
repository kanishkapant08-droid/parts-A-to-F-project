"""Part F: send real requests to the running server and write docs/api_log.md (needs the server on port 8000)."""
import json
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = "http://127.0.0.1:8000"
START = "HF_HUB_OFFLINE=1 uvicorn app:app --host 127.0.0.1 --port 8000"


def call(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req) as r:
            status, body = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, body = e.code, json.loads(e.read())
    return status, body, (time.perf_counter() - t) * 1000


orders = pd.read_csv("data/processed/orders_clean.csv")


def order_payload(i):
    r = orders.iloc[i].drop(labels=["refund_requested"])
    d = r.to_dict()
    d["order_date"] = pd.to_datetime(d["order_date"]).strftime("%Y-%m-%d")
    d["is_high_value_order"] = bool(d["is_high_value_order"])
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


bad_order = order_payload(0)
bad_order["restaurant_rating"] = 9.7  # outside the allowed 1 to 5 range

sets = {
    "POST /predict-risk": ("/predict-risk", [order_payload(0), order_payload(1), bad_order]),
    "POST /triage": ("/triage", [{"text": "my order is very late, it was supposed to arrive 40 minutes ago"},
                                 {"text": "money got debited from my account but the order was not confirmed"},
                                 {"text": ""}]),
    "POST /ask": ("/ask", [{"message": "ORD000266 was delivered so late, what do I get?", "session_id": "demo-1"},
                           {"message": "How long does a card refund take?", "session_id": "demo-1"},
                           {"message": "hello", "session_id": ""}]),
}

L = ["# API log (Part F)", "", "## Start-up command", "", "```bash", START, "```", "",
     "Run from the repository root; the server listens on localhost only. Health check:", ""]
s, b, ms = call("/health")
L += ["```", f"GET /health -> {s} in {ms:.1f} ms", json.dumps(b), "```", ""]

for title, (path, payloads) in sets.items():
    L += [f"## {title}", ""]
    for i, p in enumerate(payloads, 1):
        s, b, ms = call(path, p)
        kind = "invalid request (rejected)" if i == 3 else "valid request"
        shown = json.dumps(b) if len(json.dumps(b)) < 1800 else json.dumps(b)[:1800] + " ... (truncated)"
        L += [f"### Request {i}: {kind}", "", "Request:", "", "```json", json.dumps(p, indent=2), "```", "",
              f"Response (HTTP {s}, {ms:.1f} ms):", "", "```json", shown, "```", ""]
        print(path, i, s, f"{ms:.1f} ms")

open("docs/api_log.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written docs/api_log.md")