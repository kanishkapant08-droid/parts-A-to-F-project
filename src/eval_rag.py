"""Part D: retrieval evaluation and score evidence for MIN_SCORE."""
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.embeddings import embed_texts
from src.rag import load_policies, section_chunker, fixed_chunker, cosine_sim, retrieve

QUESTIONS = [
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
OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

text = load_policies()
sec = section_chunker(text)
span = {c["id"]: (c["start"], c["end"]) for c in sec}
fix = fixed_chunker(text, 200)
Ef = embed_texts([c["text"] for c in fix])


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def overlaps(c, pid):
    s, e = span[pid]
    return c["start"] < e and c["end"] > s


def policy_of(c):
    return max(span, key=lambda p: min(c["end"], span[p][1]) - max(c["start"], span[p][0]))


def keyword_top3(q):
    qw = words(q) - set(ENGLISH_STOP_WORDS)
    scored = [(len(qw & words(c["text"])), c["id"]) for c in sec]
    scored.sort(key=lambda x: -x[0])  # stable sort: ties keep P01..P12 order
    return scored[:3], qw


def yn(ok):
    return "yes" if ok else "NO"


hits = {"sec1": 0, "sec3": 0, "fix1": 0, "fix3": 0, "kw1": 0, "kw3": 0}
kw_fail_sem_ok, sem_fail = [], []

print("| # | Question | Correct | Section top-1 | Fixed top-1 (policy) | Keyword top-1 (score) |")
print("|---|---|---|---|---|---|")
for i, (q, p) in enumerate(QUESTIONS, 1):
    r = retrieve(q, k=3)
    ids = [x["id"] for x in r]
    qv = embed_texts([q])[0]
    sims = [cosine_sim(qv, v) for v in Ef]
    top = [fix[j] for j in np.argsort(sims)[::-1][:3]]
    kw, qw = keyword_top3(q)
    kw_ids = [pid for sc, pid in kw]
    s1, s3 = ids[0] == p, p in ids
    f1, f3 = overlaps(top[0], p), any(overlaps(c, p) for c in top)
    k1, k3 = kw_ids[0] == p, p in kw_ids
    for key, v in zip(hits, [s1, s3, f1, f3, k1, k3]):
        hits[key] += int(v)
    if s1 and not k1:
        kw_fail_sem_ok.append((i, q, p, kw_ids[0], sorted(qw)))
    if not s1:
        sem_fail.append((i, q, p, ids))
    print(f"| {i} | {q} | {p} | {ids[0]} ({yn(s1)}) | {top[0]['id']} -> {policy_of(top[0])} ({yn(f1)}) | {kw_ids[0]} score {kw[0][0]} ({yn(k1)}) |")

print("\nHit counts out of 12:")
for name, a, b in [("Section chunks", "sec1", "sec3"),
                   ("Fixed 200-char chunks", "fix1", "fix3"),
                   ("Keyword baseline", "kw1", "kw3")]:
    print(f"- {name}: hit@1 = {hits[a]}/12 ({hits[a] / 12:.0%}), hit@3 = {hits[b]}/12 ({hits[b] / 12:.0%})")

print("\nKeyword baseline fails but semantic succeeds (question, keyword top-1, query words after stop-word removal):")
for i, q, p, k, qw in kw_fail_sem_ok:
    print(f"- Q{i} ({p}): {q} | keyword top-1 {k} | words {qw}")

print("\nSemantic top-1 failures (question, correct policy, top-3 returned):")
for i, q, p, ids in sem_fail:
    print(f"- Q{i}: {q} | correct {p} | got {ids}")

print("\nTop-1 cosine scores:")
print("| Query | Type | Top-1 | Score |")
print("|---|---|---|---|")
ins, oos = [], []
for q, p in QUESTIONS:
    r = retrieve(q, k=1)[0]
    ins.append(r["score"])
    print(f"| {q} | in-scope ({p}) | {r['id']} | {r['score']:.4f} |")
for q in OUT_OF_SCOPE:
    r = retrieve(q, k=1)[0]
    oos.append(r["score"])
    print(f"| {q} | out-of-scope | {r['id']} | {r['score']:.4f} |")

lo, hi = min(ins), max(oos)
mid = (lo + hi) / 2
print(f"\nLowest in-scope top-1 score: {lo:.4f} | highest out-of-scope top-1 score: {hi:.4f}")
print(f"Midpoint: {mid:.4f}")
print(f"In-scope below the midpoint (wrongly refused): {sum(s < mid for s in ins)}/12")
print(f"Out-of-scope at or above the midpoint (wrongly answered): {sum(s >= mid for s in oos)}/3")