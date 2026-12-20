# Agent report (Part E)

## 1. Tools (src/tools.py)

| Tool | What it does | Key return fields |
|---|---|---|
| get_order_details(order_id) | Looks the order up in data/processed/orders_clean.csv | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level; `error` for a malformed or unknown ID |
| check_delay_compensation(order_id) | Applies policy P01: delay of 60+ minutes gives INR 100, 30+ minutes gives INR 50, otherwise INR 0 | delay_min, compensation_inr, policy_id |
| predict_refund_risk(order_id) | Builds the features with the Part A code and scores the order with models/model_v2.pkl | risk_probability, threshold (RISK_THRESHOLD), is_high_risk |
| search_policy(query) | Part D retrieval, top 3 policy chunks | results: id, text, score |

A well-formed order ID matches ORD followed by exactly six digits. Malformed or unknown IDs return an `error` key and never raise.

## 2. The agent loop (src/agent.py)

run_agent(message, session) runs four stages. **Perceive** builds the input: raw text, well-formed and malformed order IDs found by a regular expression, and the ticket category from classify_ticket. **Reason** validates first, then picks tools with the explicit rule table below and records a Thought. **Act** calls the tools. **Observe** puts the tool results into the Context section of build_prompt and calls mock_llm. Every trace entry has the keys thought, action, action_input, observation.

### Rule table (the first matching rule applies)

| # | Condition | Tools called |
|---|---|---|
| 1 | Empty or whitespace-only message | none; polite refusal |
| 2 | An ORD token that is not ORD plus exactly six digits | none; polite refusal |
| 3 | Well-formed order ID in the message (any ticket category) | get_order_details; if it returns the not-found error, stop with a polite refusal and call no other tool; otherwise check_delay_compensation, and predict_refund_risk if the message mentions a refund |
| 4 | The customer asks to be reminded of their name or order | none; answered from the key facts, tagged [MEMORY] |
| 5 | Lateness or compensation wording, no order ID, and a remembered order ID | the same tools as rule 3, using the remembered ID |
| 6 | The customer asks what they said earlier | none; answered from vector-memory recall, tagged [MEMORY] |
| 7 | The customer only introduces themselves | none; key facts stored and greeted, tagged [MEMORY] |
| 8 | Anything else (a policy question) | search_policy; refused when the top score is below MIN_SCORE |

The ticket class label is only used to describe the message; the order-ID rules apply whatever the class.

## 3. Validation behaviour

The three refusals, as run by src/run_scenarios.py:

- Message 'Where is ORD00026?': tools called none; answer: Sorry, 'ORD00026' is not a valid order number. Order numbers look like ORD followed by six digits, for example ORD000123. Please check it and send it again.
- Message '   ': tools called none; answer: Sorry, your message looks empty. Please tell me what you need help with, for example an order number or a care policy question.
- Message 'ORD999999 never reached me': tools called ['get_order_details']; answer: Sorry, I could not find order ORD999999. Please check the order number and try again.

## 4. Memory (src/memory.py)

- **Conversation buffer:** a list of {role, text} dictionaries holding every turn.
- **Key facts:** name (from 'I am' or 'My name is'), city (from 'from') and the last order ID mentioned, read with .get() and a default so a missing fact never raises an error.
- **Vector memory:** each user turn is embedded with all-MiniLM-L6-v2 and stored with its turn number; recall(query, k=2) returns the most similar past turns by cosine similarity.
- **Context-window guard:** MAX_CONTEXT_TOKENS = 150, tokens approximated as whitespace-separated words. history_for_prompt() returns the most recent turns that fit; older turns drop out of this view only and are never deleted from the vector memory or the key facts.

Which component supplied each required answer:

| Turn | Answer came from |
|---|---|
| 3 (no order ID in the message) | key facts: the remembered last order ID ORD000266, then get_order_details and check_delay_compensation |
| 11 | key facts (name and last order), after the older turns had dropped out of the buffer view |
| 12 | vector-memory recall of turn 6 (the registered mobile number question), with the similarity score shown below |

## 5. Scripted 12-turn session

### Turn 1
- User: Hi, I am Aarav from Pune.
- Answer: Hello Aarav from Pune, nice to meet you. Share an order number or ask a care policy question and I will help. [MEMORY]
- Tools called: none
- Buffer view: 29 tokens (limit 150); older turns dropped from the view: 0
- Recalled turns: -

### Turn 2
- User: My order ORD000266 was very late.
- Answer: Order ORD000266 was promised in 30 minutes and delivered in 134, a delay of 104 minutes. Under policy P01 you receive INR 100 as wallet credit. [P01]
- Tools called: ['get_order_details', 'check_delay_compensation']
- Buffer view: 62 tokens (limit 150); older turns dropped from the view: 0
- Recalled turns: turn 1 (similarity 0.1524)

### Turn 3
- User: Will I get any compensation for it?
- Answer: Order ORD000266 was promised in 30 minutes and delivered in 134, a delay of 104 minutes. Under policy P01 you receive INR 100 as wallet credit. [P01]
- Tools called: ['get_order_details', 'check_delay_compensation']
- Buffer view: 96 tokens (limit 150); older turns dropped from the view: 0
- Recalled turns: turn 2 (similarity 0.1132); turn 1 (similarity 0.0451)

### Turn 4
- User: Also what is the refund timeline for UPI?
- Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- Tools called: ['search_policy']
- Buffer view: 149 tokens (limit 150); older turns dropped from the view: 0
- Recalled turns: turn 2 (similarity 0.2707); turn 3 (similarity 0.2178)

### Turn 5
- User: Can I use two promo codes next time?
- Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- Tools called: ['search_policy']
- Buffer view: 149 tokens (limit 150); older turns dropped from the view: 3
- Recalled turns: turn 2 (similarity 0.2399); turn 3 (similarity 0.1533)

### Turn 6
- User: How do I change my registered mobile number?
- Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- Tools called: ['search_policy']
- Buffer view: 130 tokens (limit 150); older turns dropped from the view: 6
- Recalled turns: turn 5 (similarity 0.2203); turn 2 (similarity 0.1347)

### Turn 7
- User: Do Gold members get free delivery?
- Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- Tools called: ['search_policy']
- Buffer view: 115 tokens (limit 150); older turns dropped from the view: 8
- Recalled turns: turn 2 (similarity 0.1921); turn 3 (similarity 0.1879)

### Turn 8
- User: The app freezes on the cart page.
- Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- Tools called: ['search_policy']
- Buffer view: 148 tokens (limit 150); older turns dropped from the view: 9
- Recalled turns: turn 2 (similarity 0.1882); turn 7 (similarity 0.1296)

### Turn 9
- User: What is the cancellation fee after the restaurant accepts?
- Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- Tools called: ['search_policy']
- Buffer view: 131 tokens (limit 150); older turns dropped from the view: 12
- Recalled turns: turn 4 (similarity 0.3241); turn 7 (similarity 0.3065)

### Turn 10
- User: Is Cash on Delivery allowed for a 2500 rupee order?
- Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- Tools called: ['search_policy']
- Buffer view: 134 tokens (limit 150); older turns dropped from the view: 14
- Recalled turns: turn 7 (similarity 0.42); turn 9 (similarity 0.2303)

### Turn 11
- User: Remind me which order I complained about and what is my name?
- Answer: Your name is Aarav and the last order you mentioned is ORD000266. [MEMORY]
- Tools called: none
- Buffer view: 118 tokens (limit 150); older turns dropped from the view: 16
- Recalled turns: turn 2 (similarity 0.4922); turn 3 (similarity 0.188)

### Turn 12
- User: What did I ask earlier about changing my number?
- Answer: Earlier, in turn 6, you asked: How do I change my registered mobile number? (recalled by vector memory, similarity 0.5552). [MEMORY]
- Tools called: none
- Buffer view: 148 tokens (limit 150); older turns dropped from the view: 16
- Recalled turns: turn 6 (similarity 0.5552); turn 11 (similarity 0.3059)

### Acceptance checks

```
buffer view never above the limit: True
turn 3 states delay 104 and INR 100: True
turn 11 names ORD000266 and Aarav: True
turn 11 older turns dropped from the buffer view: True
turn 12 recalled turn: 6 | similarity: 0.5552
turn 12 names turn 6: True
```

## 6. Eight scenarios (fresh session each)

| # | Message | Tools called | Delay / INR | Tag | Matches expected |
|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation | 104 / 100 | P01 | yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation | 58 / 50 | P01 | yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation | 30 / 50 | P01 | yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation | 29 / 0 | P01 | yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation | 8 / 0 | P01 | yes |
| 6 | ORD999999 never reached me | get_order_details | - / - | - | yes |
| 7 | Where is ORD00026? | none | - / - | - | yes |
| 8 | How long does a card refund take? | search_policy | - / - | P02 | yes |

## 7. Single agent or several

I built a single agent because every task here is short, shares the same memory and needs the same few tools.
Splitting would add hand-offs, extra prompts and more places for facts to get lost, without making any answer better.
One agent can also keep one trace, which makes each decision easy to audit.
I would split it when a part needs different permissions, different data or its own evaluation.
For example, a refund-approval agent that can change money would be separated from a read-only policy-answering agent.
I would then use three agents: a triage agent (ticket class, order ID and validation), an order agent (the lookup, compensation and risk tools) and a policy agent (retrieval and answer).
The triage agent hands the order agent the validated order ID and the category, and hands the policy agent the question text.
The order agent returns the tool results, and the policy agent returns the cited policy ID, so the final answer can combine them.
A human review step (policy P12) would sit between the order agent and any automatic rejection of a high-risk order.
