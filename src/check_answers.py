"""Part D hallucination check: 12 in-scope and 3 out-of-scope questions through answer()."""
import re

from src.llm import answer, build_prompt, mock_llm, MIN_SCORE, NO_ANSWER
from src.rag import retrieve

IN_SCOPE = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

print(f"MIN_SCORE = {MIN_SCORE}")
print("| Query | Expected | Top-1 | Score | Answer tag |")
print("|---|---|---|---|---|")
correct = refused_in = 0
for q, p in IN_SCOPE:
    top = retrieve(q, k=1)[0]
    a = answer(q)
    m = re.search(r"\[(\w+)\]$", a)
    tag = m.group(1) if m else "REFUSED"
    correct += tag == p
    refused_in += a == NO_ANSWER
    print(f"| {q} | {p} | {top['id']} | {top['score']:.4f} | {tag} |")
refused_out = 0
for q in OUT:
    top = retrieve(q, k=1)[0]
    a = answer(q)
    refused_out += a == NO_ANSWER
    print(f"| {q} | (none) | {top['id']} | {top['score']:.4f} | {'REFUSED' if a == NO_ANSWER else a} |")

print(f"\nIn-scope answers citing the correct policy ID: {correct}/12")
print(f"In-scope questions wrongly refused at MIN_SCORE: {refused_in}/12")
print(f"Out-of-scope questions correctly refused: {refused_out}/3 (exact text: {NO_ANSWER!r})")

q = IN_SCOPE[4][0]
p = build_prompt(q, retrieve(q, k=2), [{"role": "user", "text": "hi"}])
print("\nprompt has all five sections:", all(f"### {s}" in p for s in ["Goal", "Context", "Constraint", "Format", "Example"]))
print("mock_llm deterministic:", mock_llm(p) == mock_llm(p))
print("example answer:", answer(q))