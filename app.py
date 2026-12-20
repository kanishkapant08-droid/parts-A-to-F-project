"""Swiggy Care Copilot API (Part F). Run: HF_HUB_OFFLINE=1 uvicorn app:app --host 127.0.0.1 --port 8000"""
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
SESSIONS = {}  # one Memory per session_id


@asynccontextmanager
async def lifespan(app):
    # warm up the models so the first real request is not slow
    classify_ticket("warm up")
    run_agent("How long does a card refund take?", Memory())
    yield


app = FastAPI(title="Swiggy Care Copilot", lifespan=lifespan)


class OrderIn(BaseModel):
    """A cleaned order (everything except refund_requested), as predict_one needs it."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=20)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(gt=0, le=300)
    actual_delivery_min: int = Field(gt=0, le=600)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=16, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool = False


class TicketIn(BaseModel):
    text: str = Field(min_length=1)


class AskIn(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


def plain(x):
    """Make agent output JSON-safe (numpy numbers etc.)."""
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    try:
        prob = predict_one(order.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"order_id": order.order_id, "risk_probability": round(prob, 4),
            "risk_threshold": RISK_THRESHOLD, "is_high_risk": bool(prob >= RISK_THRESHOLD),
            "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskIn):
    memory = SESSIONS.setdefault(req.session_id, Memory())
    result = run_agent(req.message, memory)
    return plain({"session_id": req.session_id, "answer": result["answer"], "trace": result["trace"],
                  "tools_called": result["tools_called"]})