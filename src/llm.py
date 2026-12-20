"""Prompt builder, deterministic mock LLM and answer() (Part D)."""
import re

from src.rag import retrieve

# Midpoint between the lowest in-scope and the highest out-of-scope top-1 cosine score
# (docs/outputs/rag_eval_output.txt): all 12 in-scope questions score above it, all 3 out-of-scope below it.
MIN_SCORE = 0.2061
NO_ANSWER = "No policy found for this question."
MAX_ANSWER_WORDS = 60

STATIC_PROMPT = """# Care assistant prompt

### Goal
Answer the customer's question about Swiggy care policy using only the Context below.

### Constraint
- Answer only from the Context. Do not use outside knowledge or invent rules.
- Cite the source tag of the policy you used, for example [P05].
- If the Context does not contain the answer, say so plainly: No policy found for this question.
- Keep the answer under 80 words.

### Format
One to three plain sentences, then the source tag in square brackets at the end, for example: ... [P05]
If the Context is insufficient, reply with exactly: No policy found for this question.

### Example
Example 1 (answers with a citation)
Context: [P05] P05 - Failed Payments with Amount Deducted. If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Question: My money was deducted but the order failed.
Answer: The amount is reversed automatically within 48 hours. [P05]

Example 2 (refuses because no policy applies)
Context: INSUFFICIENT: no policy in the Context answers this question.
Question: What is the capital of Australia?
Answer: No policy found for this question.
"""


def build_prompt(query, chunks, history=None):
    """One prompt string: Goal, Constraint, Format, Example, then Context, History and the Question.
    chunks: list of dicts with 'id' (policy ID or 'MEMORY') and 'text'. Empty list = insufficient context."""
    if chunks:
        ctx = "\n".join(f"[{c['id']}] {' '.join(str(c['text']).split())}" for c in chunks)
    else:
        ctx = "INSUFFICIENT: no policy in the Context answers this question."
    hist = "\n".join(f"{t['role']}: {t['text']}" for t in (history or [])) or "(none)"
    return (STATIC_PROMPT + "\n### Context\n" + ctx + "\n\n### History\n" + hist
            + "\n\n### Question\n" + query + "\n\n### Answer\n")


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: answers from the first Context chunk, ends with its source tag."""
    start = prompt.rfind("### Context")
    if start == -1:
        return NO_ANSWER
    body = re.split(r"\n### ", prompt[start + len("### Context"):])[0]
    lines = [l.strip() for l in body.strip().splitlines() if l.strip()]
    if not lines or lines[0].startswith("INSUFFICIENT"):
        return NO_ANSWER
    m = re.match(r"^\[([^\]]+)\]\s*(.*)$", lines[0])
    if not m:
        return NO_ANSWER
    tag, text = m.group(1), m.group(2)
    text = re.sub(r"^P\d{2} - [^.]*\.\s*", "", text)
    kept = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        if len(" ".join(kept + [s]).split()) > MAX_ANSWER_WORDS:
            break
        kept.append(s)
    answer_text = " ".join(kept) or " ".join(text.split()[:MAX_ANSWER_WORDS])
    return f"{answer_text} [{tag}]"


def answer(query, history=None):
    """Retrieve, check the top-1 score against MIN_SCORE, build the prompt and call the mock LLM."""
    results = retrieve(query, k=3)
    chunks = results if results and results[0]["score"] >= MIN_SCORE else []
    return mock_llm(build_prompt(query, chunks, history))