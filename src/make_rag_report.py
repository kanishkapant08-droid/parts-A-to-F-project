"""Builds docs/rag_report.md from the saved Part D output files."""
import ast
import re
from pathlib import Path

from src.rag import load_policies, section_chunker

O = Path("docs/outputs")


def rd(name):
    return (O / name).read_text(encoding="utf-8")


def between(t, a, b=None):
    i = t.index(a) + len(a)
    j = t.index(b, i) if b else len(t)
    return t[i:j].strip()


basics, ev, ans = rd("rag_basics_output.txt"), rd("rag_eval_output.txt"), rd("rag_answers_output.txt")
F = "`" * 3
pol = {c["id"]: set(re.findall(r"[a-z0-9]+", c["text"].lower())) for c in section_chunker(load_policies())}

table = ev.split("\nHit counts")[0].strip()
hits = between(ev, "Hit counts out of 12:", "\nKeyword baseline fails")
kw_block = between(ev, "(question, keyword top-1, query words after stop-word removal):", "\nSemantic top-1 failures")
sem_block = between(ev, "(question, correct policy, top-3 returned):", "\nTop-1 cosine scores:")
scores = between(ev, "Top-1 cosine scores:", "\nLowest in-scope")
evidence = ev[ev.index("Lowest in-scope"):].strip()
min_score = re.search(r"MIN_SCORE = ([0-9.]+)", ans).group(1)

kw_lines = []
for l in kw_block.splitlines():
    m = re.match(r"- Q(\d+) \((P\d+)\): (.*) \| keyword top-1 (P\d+) \| words (.*)$", l)
    if not m:
        continue
    n, p, q, k, w = m.groups()
    qw = ast.literal_eval(w)
    missing = [x for x in qw if x not in pol[p]]
    kw_lines.append(f"- Q{n} ({p}): the question says {missing} but {p} never uses those words, so the keyword "
                    f"baseline picked {k} instead. This is a vocabulary gap: everyday wording versus the handbook's wording.")

sem_lines = []
for l in sem_block.splitlines():
    m = re.match(r"- Q(\d+): (.*) \| correct (P\d+) \| got (\[.*\])$", l)
    if not m:
        continue
    n, q, p, got = m.groups()
    got = ast.literal_eval(got)
    qw = set(re.findall(r"[a-z0-9]+", q.lower()))
    near = sorted(qw & pol[got[0]])[:4]
    where = f"{p} is still in the top 3, so hit@3 succeeds" if p in got else f"{p} is not in the top 3"
    sem_lines.append(f"- Q{n} ({p}): {got[0]} ranked first, and the question shares words such as {near} with {got[0]}; "
                     f"the handbook states {p} in different words than the customer, and two policies overlap in topic. {where}.")

L = ["# RAG report (Part D)", "",
     "## 1. Chunking", "",
     "The section chunker makes one chunk per policy (P01 to P12), keeping the policy ID. The fixed-size chunker cuts "
     "the whole handbook into 200-character pieces. Counts, the three mid-word chunks, the embedding shapes, the "
     "cosine_sim check and the retrieve ordering check come from docs/outputs/rag_basics_output.txt:", "",
     F, basics, F, "",
     "Cutting at a fixed length splits words and sentences (for example a chunk ends in the middle of a heading), so a "
     "chunk can start with half a sentence and lose the policy ID it belongs to; the embedding then represents a "
     "fragment, and a retrieved fragment can mislead the answer.", "",
     "## 2. Retrieval evaluation (12 labelled questions)", "",
     "hit@1 means the correct policy is the top result; hit@3 means it is in the top three (a fixed-size chunk counts "
     "as correct if it overlaps the correct policy's text). The keyword baseline scores a chunk by the number of "
     "query words it contains after lowercasing and stop-word removal.", "",
     F, hits, F, "",
     "Every question with the top-1 result of each method (docs/outputs/rag_eval_output.txt):", "", table, "",
     "### Where the keyword baseline fails and semantic retrieval succeeds", "", "\n".join(kw_lines), "",
     "### Where semantic retrieval fails", "", "\n".join(sem_lines) or "None.", "",
     "## 3. Prompt and mock LLM", "",
     "build_prompt (src/llm.py) returns one string with the labelled sections Goal, Constraint, Format, Example "
     "(two worked examples: one with a citation, one refusal), then Context (retrieved chunks, each prefixed with its "
     "source tag), History and the Question. The static part is saved as prompts/system_prompt.md. mock_llm is a "
     "deterministic function: it parses the last Context section, answers from the first chunk and ends with its "
     "source tag, and returns exactly 'No policy found for this question.' when the context is marked insufficient. "
     "It calls no network service.", "",
     "## 4. Hallucination check", "",
     f"MIN_SCORE = {min_score}, the midpoint between the lowest in-scope and the highest out-of-scope top-1 cosine "
     "score, so one threshold separates the two groups on this data:", "",
     F, evidence, F, "", "Top-1 scores for all 15 queries:", "", scores, "",
     "Results of answer() on the 12 in-scope and 3 out-of-scope questions "
     "(docs/outputs/rag_answers_output.txt):", "", F, ans, F, "",
     "Limitation: MIN_SCORE was chosen using these same 15 queries, and the gap between the groups is small, so a "
     "paraphrased in-scope question could still fall below it and be refused.", "",
     "## 5. RAG versus fine-tuning", "",
     "The policy handbook changes often: the 30-minute and 60-minute delay limits or the INR credit amounts can change.",
     "With retrieval, an update means editing policies.md and rebuilding the store, which takes seconds.",
     "With fine-tuning, every policy change means preparing training data, retraining and re-testing a model.",
     "A fine-tuned model can also keep quoting a rule it learned before the change, with no way to see where it came from.",
     "Retrieval returns the exact policy text and its ID, so the answer can cite it and a person can check it.",
     "The system can refuse when nothing relevant is found, instead of inventing a rule.",
     "The cost is retrieval errors: the wrong policy can rank first (see section 2), which is why the score threshold exists.",
     "A trained model is the better tool for the refund-risk prediction (Part B): it must learn weak statistical "
     "patterns from thousands of labelled orders, and there is no document to look up and quote.", ""]
Path("docs/rag_report.md").write_text("\n".join(L), encoding="utf-8")
print("written, lines:", len(L), "| keyword-gap rows:", len(kw_lines), "| semantic-miss rows:", len(sem_lines))