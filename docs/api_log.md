# API log (Part F)

## Start-up command

```bash
HF_HUB_OFFLINE=1 uvicorn app:app --host 127.0.0.1 --port 8000
```

Run from the repository root; the server listens on localhost only. Health check:

```
GET /health -> 200 in 26.2 ms
{"status": "ok", "model_version": "v2"}
```

## POST /predict-risk

### Request 1: valid request

Request:

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response (HTTP 200, 52.8 ms):

```json
{"order_id": "ORD001627", "risk_probability": 0.2514, "risk_threshold": 0.2, "is_high_risk": true, "model_version": "v2"}
```

### Request 2: valid request

Request:

```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```

Response (HTTP 200, 15.7 ms):

```json
{"order_id": "ORD001259", "risk_probability": 0.0346, "risk_threshold": 0.2, "is_high_risk": false, "model_version": "v2"}
```

### Request 3: invalid request (rejected)

Request:

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 9.7,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response (HTTP 422, 2.0 ms):

```json
{"detail": [{"type": "less_than_equal", "loc": ["body", "restaurant_rating"], "msg": "Input should be less than or equal to 5", "input": 9.7, "ctx": {"le": 5.0}}]}
```

## POST /triage

### Request 1: valid request

Request:

```json
{
  "text": "my order is very late, it was supposed to arrive 40 minutes ago"
}
```

Response (HTTP 200, 17.3 ms):

```json
{"category": "late_delivery", "confidence": 1.0}
```

### Request 2: valid request

Request:

```json
{
  "text": "money got debited from my account but the order was not confirmed"
}
```

Response (HTTP 200, 16.2 ms):

```json
{"category": "payment_failure", "confidence": 1.0}
```

### Request 3: invalid request (rejected)

Request:

```json
{
  "text": ""
}
```

Response (HTTP 422, 1.8 ms):

```json
{"detail": [{"type": "string_too_short", "loc": ["body", "text"], "msg": "String should have at least 1 character", "input": "", "ctx": {"min_length": 1}}]}
```

## POST /ask

### Request 1: valid request

Request:

```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "demo-1"
}
```

Response (HTTP 200, 48.4 ms):

```json
{"session_id": "demo-1", "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134, a delay of 104 minutes. Under policy P01 you receive INR 100 as wallet credit. [P01]", "trace": [{"thought": "Order ID ORD000266 found in the message; look the order up first.", "action": "get_order_details", "action_input": {"order_id": "ORD000266"}, "observation": {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406, "membership_level": "Gold"}}, {"thought": "A valid order is known, so apply policy P01 to its delay.", "action": "check_delay_compensation", "action_input": {"order_id": "ORD000266"}, "observation": {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}}, {"thought": "Observe: compose the answer from the first context chunk with the mock LLM.", "action": "mock_llm", "action_input": {"first_context_tag": "P01"}, "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134, a delay of 104 minutes. Under policy P01 you receive INR 100 as wallet credit. [P01]"}], "tools_called": ["get_order_details", "check_delay_compensation"]}
```

### Request 2: valid request

Request:

```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-1"
}
```

Response (HTTP 200, 48.4 ms):

```json
{"session_id": "demo-1", "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]", "trace": [{"thought": "No order ID is needed, so treat this as a policy question and retrieve the matching policy.", "action": "search_policy", "action_input": {"query": "How long does a card refund take?"}, "observation": [{"id": "P02", "score": 0.668}, {"id": "P05", "score": 0.3242}, {"id": "P01", "score": 0.3027}]}, {"thought": "Observe: compose the answer from the first context chunk with the mock LLM.", "action": "mock_llm", "action_input": {"first_context_tag": "P02"}, "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"}], "tools_called": ["search_policy"]}
```

### Request 3: invalid request (rejected)

Request:

```json
{
  "message": "hello",
  "session_id": ""
}
```

Response (HTTP 422, 1.4 ms):

```json
{"detail": [{"type": "string_too_short", "loc": ["body", "session_id"], "msg": "String should have at least 1 character", "input": "", "ctx": {"min_length": 1}}]}
```


## Batch versus real-time prediction

Measured with src/time_predictions.py (docs/outputs/timing_output.txt), after one warm-up call:

```
| Mode | Calls | Total time | Time per order |
|---|---|---|---|
| predict_one (average of 100 calls) | 100 | 1.289 s | 12.891 ms |
| predict_batch (all 4000 orders, one call) | 1 | 0.038 s | 0.009 ms |

Average predict_one time over 100 calls: 12.891 ms
predict_batch total time for 4000 orders: 0.038 s
Max abs difference, predict_one vs predict_batch (20 orders, in memory): 0.00e+00
Max abs difference after the CSV round trip (20 orders): 4.13e-09
Agree within 1e-9 in memory: True | within 1e-6 through CSV: True
Flagged as high risk at RISK_THRESHOLD: 499 of 4000
```

Use cases in this project:

- **Batch (predict_batch):** the nightly list of orders to check proactively. All of the day's delivered orders are scored in one call (about 0.009 ms per order), and the orders at or above RISK_THRESHOLD go on a review list before customers complain; nobody is waiting for the answer.
- **Real time (predict_one, /predict-risk):** a live chat or call where an agent or the Part E agent needs the risk of one specific order right now. It costs about 13 ms per order, which is fast enough for a conversation, but too slow to run over every order one by one.
- **Why:** batch amortises the feature building and model loading over thousands of rows; real time pays that cost on every call but returns an answer immediately for one record.
- Both modes use the same code path, so they return identical probabilities (maximum difference 0.0 in memory).
