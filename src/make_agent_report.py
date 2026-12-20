"""Builds docs/agent_report.md from docs/outputs/agent_run_output.txt."""
from pathlib import Path

run = Path("docs/outputs/agent_run_output.txt").read_text(encoding="utf-8")
F = "`" * 3
session = run.split("## Checks")[0].replace("## 12-turn session", "").strip()
checks = run.split("## Checks")[1].split("## 8 scenarios")[0].strip()
scen = run.split("## 8 scenarios")[1].split("## Validation refusals")[0].strip()
refusals = run.split("## Validation refusals")[1].strip()

L = ["# Agent report (Part E)", "",
 "## 1. Tools (src/tools.py)", "",
 "| Tool | What it does | Key return fields |", "|---|---|---|",
 "| get_order_details(order_id) | Looks the order up in data/processed/orders_clean.csv | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level; `error` for a malformed or unknown ID |",
 "| check_delay_compensation(order_id) | Applies policy P01: delay of 60+ minutes gives INR 100, 30+ minutes gives INR 50, otherwise INR 0 | delay_min, compensation_inr, policy_id |",
 "| predict_refund_risk(order_id) | Builds the features with the Part A code and scores the order with models/model_v2.pkl | risk_probability, threshold (RISK_THRESHOLD), is_high_risk |",
 "| search_policy(query) | Part D retrieval, top 3 policy chunks | results: id, text, score |", "",
 "A well-formed order ID matches ORD followed by exactly six digits. Malformed or unknown IDs return an `error` key and never raise.", "",
 "## 2. The agent loop (src/agent.py)", "",
 "run_agent(message, session) runs four stages. **Perceive** builds the input: raw text, well-formed and malformed order IDs "
 "found by a regular expression, and the ticket category from classify_ticket. **Reason** validates first, then picks tools "
 "with the explicit rule table below and records a Thought. **Act** calls the tools. **Observe** puts the tool results into the "
 "Context section of build_prompt and calls mock_llm. Every trace entry has the keys thought, action, action_input, observation.", "",
 "### Rule table (the first matching rule applies)", "",
 "| # | Condition | Tools called |", "|---|---|---|",
 "| 1 | Empty or whitespace-only message | none; polite refusal |",
 "| 2 | An ORD token that is not ORD plus exactly six digits | none; polite refusal |",
 "| 3 | Well-formed order ID in the message (any ticket category) | get_order_details; if it returns the not-found error, stop with a polite refusal and call no other tool; otherwise check_delay_compensation, and predict_refund_risk if the message mentions a refund |",
 "| 4 | The customer asks to be reminded of their name or order | none; answered from the key facts, tagged [MEMORY] |",
 "| 5 | Lateness or compensation wording, no order ID, and a remembered order ID | the same tools as rule 3, using the remembered ID |",
 "| 6 | The customer asks what they said earlier | none; answered from vector-memory recall, tagged [MEMORY] |",
 "| 7 | The customer only introduces themselves | none; key facts stored and greeted, tagged [MEMORY] |",
 "| 8 | Anything else (a policy question) | search_policy; refused when the top score is below MIN_SCORE |", "",
 "The ticket class label is only used to describe the message; the order-ID rules apply whatever the class.", "",
 "## 3. Validation behaviour", "",
 "The three refusals, as run by src/run_scenarios.py:", "", refusals, "",
 "## 4. Memory (src/memory.py)", "",
 "- **Conversation buffer:** a list of {role, text} dictionaries holding every turn.",
 "- **Key facts:** name (from 'I am' or 'My name is'), city (from 'from') and the last order ID mentioned, read with .get() and a default so a missing fact never raises an error.",
 "- **Vector memory:** each user turn is embedded with all-MiniLM-L6-v2 and stored with its turn number; recall(query, k=2) returns the most similar past turns by cosine similarity.",
 "- **Context-window guard:** MAX_CONTEXT_TOKENS = 150, tokens approximated as whitespace-separated words. history_for_prompt() returns the most recent turns that fit; older turns drop out of this view only and are never deleted from the vector memory or the key facts.", "",
 "Which component supplied each required answer:", "",
 "| Turn | Answer came from |", "|---|---|",
 "| 3 (no order ID in the message) | key facts: the remembered last order ID ORD000266, then get_order_details and check_delay_compensation |",
 "| 11 | key facts (name and last order), after the older turns had dropped out of the buffer view |",
 "| 12 | vector-memory recall of turn 6 (the registered mobile number question), with the similarity score shown below |", "",
 "## 5. Scripted 12-turn session", "", session, "",
 "### Acceptance checks", "", F, checks, F, "",
 "## 6. Eight scenarios (fresh session each)", "", scen, "",
 "## 7. Single agent or several", "",
 "I built a single agent because every task here is short, shares the same memory and needs the same few tools.",
 "Splitting would add hand-offs, extra prompts and more places for facts to get lost, without making any answer better.",
 "One agent can also keep one trace, which makes each decision easy to audit.",
 "I would split it when a part needs different permissions, different data or its own evaluation.",
 "For example, a refund-approval agent that can change money would be separated from a read-only policy-answering agent.",
 "I would then use three agents: a triage agent (ticket class, order ID and validation), an order agent (the lookup, compensation and risk tools) and a policy agent (retrieval and answer).",
 "The triage agent hands the order agent the validated order ID and the category, and hands the policy agent the question text.",
 "The order agent returns the tool results, and the policy agent returns the cited policy ID, so the final answer can combine them.",
 "A human review step (policy P12) would sit between the order agent and any automatic rejection of a high-risk order.", ""]
Path("docs/agent_report.md").write_text("\n".join(L), encoding="utf-8")
print("written, lines:", len(L))