"""Part E: run the 12-turn scripted session and the 8 scenarios; print report-ready output."""
import re

from src.agent import run_agent
from src.memory import Memory, MAX_CONTEXT_TOKENS

TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

print("## 12-turn session\n")
mem = Memory()
rows, answers = [], {}
for i, msg in enumerate(TURNS, 1):
    r = run_agent(msg, mem)
    answers[i] = r["answer"]
    rec = "; ".join(f"turn {n} (similarity {s})" for n, t, s in r["recalled"]) or "-"
    print(f"### Turn {i}\n- User: {msg}\n- Answer: {r['answer']}\n- Tools called: {r['tools_called'] or 'none'}"
          f"\n- Buffer view: {r['buffer_tokens']} tokens (limit {MAX_CONTEXT_TOKENS}); "
          f"older turns dropped from the view: {r['dropped_from_view']}\n- Recalled turns: {rec}\n")
    rows.append(r)

print("## Checks\n")
print("buffer view never above the limit:", all(r["buffer_tokens"] <= MAX_CONTEXT_TOKENS for r in rows))
print("turn 3 states delay 104 and INR 100:", "104" in answers[3] and "INR 100" in answers[3])
print("turn 11 names ORD000266 and Aarav:", "ORD000266" in answers[11] and "Aarav" in answers[11])
print("turn 11 older turns dropped from the buffer view:", rows[10]["dropped_from_view"] > 0)
t12 = rows[11]
top = t12["recalled"][0] if t12["recalled"] else None
print("turn 12 recalled turn:", top[0] if top else None, "| similarity:", top[2] if top else None)
print("turn 12 names turn 6:", "turn 6" in answers[12])

print("\n## 8 scenarios\n")
print("| # | Message | Tools called | Delay / INR | Tag | Matches expected |")
print("|---|---|---|---|---|---|")
SCEN = [
    ("ORD000266 was delivered so late, what do I get?", ("104", "100"), None),
    ("Order ORD000047 arrived late", ("58", "50"), None),
    ("ORD000009 reached after a long wait", ("30", "50"), None),
    ("ORD000001 was a bit late", ("29", "0"), None),
    ("ORD000002 was fine, just checking the status", ("8", "0"), None),
    ("ORD999999 never reached me", None, ["get_order_details"]),
    ("Where is ORD00026?", None, []),
    ("How long does a card refund take?", None, ["search_policy"]),
]
for i, (m, exp, exp_tools) in enumerate(SCEN, 1):
    r = run_agent(m, Memory())
    a = r["answer"]
    d = re.search(r"delay of (\d+)", a)
    amt = re.search(r"INR (\d+)", a)
    tag = re.search(r"\[(\w+)\]$", a)
    if exp:
        ok = bool(d and amt) and (d.group(1), amt.group(1)) == exp and r["tools_called"] == ["get_order_details", "check_delay_compensation"]
    elif i == 8:
        ok = r["tools_called"] == exp_tools and bool(tag) and tag.group(1) == "P02"
    else:
        ok = r["tools_called"] == exp_tools
    print(f"| {i} | {m} | {', '.join(r['tools_called']) or 'none'} | "
          f"{(d.group(1) if d else '-')} / {(amt.group(1) if amt else '-')} | {tag.group(1) if tag else '-'} | {'yes' if ok else 'NO'} |")

print("\n## Validation refusals\n")
for m in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
    r = run_agent(m, Memory())
    print(f"- Message {m!r}: tools called {r['tools_called'] or 'none'}; answer: {r['answer']}")