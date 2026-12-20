"""Care agent (Part E): Perceive -> Reason -> Act -> Observe, with tools and memory."""
import re

from src import tools
from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.text import classify_ticket

ORDER_TOKEN = re.compile(r"\bORD\d+\b", re.I)
GOOD_ORDER = re.compile(r"^ORD\d{6}$")
LATE_WORDS = re.compile(r"\b(compensat\w*|late|delay\w*|waiting|credit)\b", re.I)
REFUND_WORDS = re.compile(r"\b(refund\w*|money back)\b", re.I)
FACTS_Q = re.compile(r"(remind me|my name|which order|complained about)", re.I)
RECALL_Q = re.compile(r"(what did i (ask|say|tell)|earlier|i asked)", re.I)

REFUSALS = {
    "empty": "Sorry, your message looks empty. Please tell me what you need help with, "
             "for example an order number or a care policy question.",
    "malformed": "Sorry, '{token}' is not a valid order number. Order numbers look like ORD followed by "
                 "six digits, for example ORD000123. Please check it and send it again.",
    "not_found": "Sorry, I could not find order {oid}. Please check the order number and try again.",
}


def perceive(message):
    """Perceive: raw text, well-formed and malformed order IDs, and the ticket category."""
    text = (message or "").strip()
    tokens = [t.upper() for t in ORDER_TOKEN.findall(text)]
    category, conf = classify_ticket(text) if text else (None, 0.0)
    return {"text": text,
            "order_ids": [t for t in tokens if GOOD_ORDER.match(t)],
            "malformed": [t for t in tokens if not GOOD_ORDER.match(t)],
            "category": category, "confidence": round(float(conf), 4)}


def _step(trace, thought, action, action_input, observation):
    trace.append({"thought": thought, "action": action,
                  "action_input": action_input, "observation": observation})


def _compensation_text(details, comp):
    base = (f"Order {details['order_id']} was promised in {details['promised_eta_min']} minutes and "
            f"delivered in {details['actual_delivery_min']}, a delay of {comp['delay_min']} minutes.")
    if comp["compensation_inr"] > 0:
        return f"{base} Under policy P01 you receive INR {comp['compensation_inr']} as wallet credit."
    return f"{base} Policy P01 gives no compensation (INR 0) for a delay below 30 minutes."


def run_agent(message, session):
    """Perceive, Reason, Act, Observe. Returns {"answer", "trace", ...} for one user message."""
    trace, called = [], []
    perceived = perceive(message)
    text = perceived["text"]

    def result(answer, recalled=()):
        return {"answer": answer, "trace": trace, "tools_called": called, "perceived": perceived,
                "turn": session.turn, "recalled": [list(r) for r in recalled],
                "buffer_tokens": session.buffer_tokens(), "dropped_from_view": session.dropped_from_view()}

    def finish(answer, recalled=()):
        session.add_ai(answer)
        return result(answer, recalled)

    if not text:
        _step(trace, "Validation: the message is empty, so there is nothing to act on.",
              "refuse", {"reason": "empty"}, "Refused politely, no tool called.")
        return result(REFUSALS["empty"])

    old = (session.get_fact("name"), session.get_fact("city"))
    turn = session.add_user(text)
    recalled = [(n, t, round(float(s), 4)) for n, t, s in session.recall(text, k=2, exclude_turn=turn)]
    history = ([{"role": "FACTS", "text": session.facts_summary()}]
               + session.history_for_prompt()
               + [{"role": "RECALLED", "text": f"turn {n}: {t}"} for n, t, _ in recalled])

    if perceived["malformed"]:
        bad = perceived["malformed"][0]
        _step(trace, f"Validation: '{bad}' is not ORD plus exactly six digits, so I must not act on it.",
              "refuse", {"order_id": bad}, "Refused politely, no tool called.")
        return finish(REFUSALS["malformed"].format(token=bad), recalled)

    oid = perceived["order_ids"][-1] if perceived["order_ids"] else None
    remembered = False
    chunks = []

    if oid is None and not FACTS_Q.search(text) and LATE_WORDS.search(text) and session.get_fact("last_order_id"):
        oid, remembered = session.get_fact("last_order_id"), True

    if oid:
        where = "taken from the remembered key facts" if remembered else "found in the message"
        details = tools.get_order_details(oid)
        called.append("get_order_details")
        _step(trace, f"Order ID {oid} {where}; look the order up first.",
              "get_order_details", {"order_id": oid}, details)
        if "error" in details:
            _step(trace, "The order was not found, so I stop here and refuse politely without calling other tools.",
                  "refuse", {"order_id": oid}, details["error"])
            return finish(REFUSALS["not_found"].format(oid=oid), recalled)
        comp = tools.check_delay_compensation(oid)
        called.append("check_delay_compensation")
        _step(trace, "A valid order is known, so apply policy P01 to its delay.",
              "check_delay_compensation", {"order_id": oid}, comp)
        chunks = [{"id": "P01", "text": _compensation_text(details, comp)}]
        if REFUND_WORDS.search(text):
            risk = tools.predict_refund_risk(oid)
            called.append("predict_refund_risk")
            _step(trace, "The message mentions a refund, so also check the refund risk of this order.",
                  "predict_refund_risk", {"order_id": oid}, risk)
            level = "at or above" if risk["is_high_risk"] else "below"
            chunks.append({"id": "RISK", "text": f"Refund risk for {oid} is {risk['risk_probability']}, "
                                                 f"{level} the threshold {risk['threshold']}."})
    elif FACTS_Q.search(text):
        name, order = session.get_fact("name", "unknown"), session.get_fact("last_order_id", "none")
        _step(trace, "The customer asks about earlier facts, so answer from the key facts, no tool needed.",
              "read_key_facts", {"keys": ["name", "last_order_id"]}, {"name": name, "last_order_id": order})
        chunks = [{"id": "MEMORY", "text": f"Your name is {name} and the last order you mentioned is {order}."}]
    elif RECALL_Q.search(text) and recalled:
        n, t, s = recalled[0]
        _step(trace, "The customer asks what they said earlier, so recall the most similar past turn from vector memory.",
              "vector_recall", {"query": text, "k": 2}, [list(r) for r in recalled])
        chunks = [{"id": "MEMORY", "text": f"Earlier, in turn {n}, you asked: {t} "
                                           f"(recalled by vector memory, similarity {s})."}]
    elif (session.get_fact("name"), session.get_fact("city")) != old and "?" not in text:
        name, city = session.get_fact("name", "there"), session.get_fact("city", "your city")
        _step(trace, "The customer only introduced themselves, so store the facts and greet; no tool needed.",
              "store_key_facts", {"name": name, "city": city}, "Key facts updated.")
        chunks = [{"id": "MEMORY", "text": f"Hello {name} from {city}, nice to meet you. "
                                           "Share an order number or ask a care policy question and I will help."}]
    else:
        res = tools.search_policy(text)
        called.append("search_policy")
        hits = res.get("results", [])
        _step(trace, "No order ID is needed, so treat this as a policy question and retrieve the matching policy.",
              "search_policy", {"query": text}, [{"id": h["id"], "score": round(h["score"], 4)} for h in hits])
        chunks = hits if hits and hits[0]["score"] >= MIN_SCORE else []

    prompt = build_prompt(text, chunks, history)
    answer = mock_llm(prompt)
    _step(trace, "Observe: compose the answer from the first context chunk with the mock LLM.",
          "mock_llm", {"first_context_tag": chunks[0]["id"] if chunks else "INSUFFICIENT"}, answer)
    return finish(answer, recalled)