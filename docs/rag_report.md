# RAG report (Part D)

## 1. Chunking

The section chunker makes one chunk per policy (P01 to P12), keeping the policy ID. The fixed-size chunker cuts the whole handbook into 200-character pieces. Counts, the three mid-word chunks, the embedding shapes, the cosine_sim check and the retrieve ordering check come from docs/outputs/rag_basics_output.txt:

```
section chunks: 12 | IDs: ['P01', 'P02', 'P03', 'P04', 'P05', 'P06', 'P07', 'P08', 'P09', 'P10', 'P11', 'P12']
fixed-size (200 chars) chunks: 15 | handbook length: 2976

Three fixed-size chunks that begin or end in the middle of a word:
- F001: ' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'
- F002: 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'
- F003: 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'

embedding shapes: section (12, 384) | fixed (15, 384)
cosine_sim vs sklearn on 30 pairs, largest abs difference: 8.881784197001252e-16
retrieve sorted descending: True
  P04  0.3832
  P03  0.3168
  P01  0.2972

```

Cutting at a fixed length splits words and sentences (for example a chunk ends in the middle of a heading), so a chunk can start with half a sentence and lose the policy ID it belongs to; the embedding then represents a fragment, and a retrieved fragment can mislead the answer.

## 2. Retrieval evaluation (12 labelled questions)

hit@1 means the correct policy is the top result; hit@3 means it is in the top three (a fixed-size chunk counts as correct if it overlaps the correct policy's text). The keyword baseline scores a chunk by the number of query words it contains after lowercasing and stop-word removal.

```
- Section chunks: hit@1 = 10/12 (83%), hit@3 = 11/12 (92%)
- Fixed 200-char chunks: hit@1 = 10/12 (83%), hit@3 = 11/12 (92%)
- Keyword baseline: hit@1 = 5/12 (42%), hit@3 = 8/12 (67%)
```

Every question with the top-1 result of each method (docs/outputs/rag_eval_output.txt):

| # | Question | Correct | Section top-1 | Fixed top-1 (policy) | Keyword top-1 (score) |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (NO) | F004 -> P04 (NO) | P04 score 2 (NO) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (yes) | F002 -> P02 (yes) | P05 score 1 (NO) |
| 3 | They forgot to include my raita | P03 | P03 (yes) | F003 -> P03 (yes) | P01 score 0 (NO) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (yes) | F004 -> P04 (yes) | P04 score 1 (yes) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (yes) | F005 -> P05 (yes) | P02 score 2 (NO) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (yes) | F007 -> P06 (yes) | P01 score 1 (NO) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (yes) | F008 -> P07 (yes) | P07 score 3 (yes) |
| 8 | Can I use two coupons together? | P08 | P08 (yes) | F009 -> P08 (yes) | P01 score 0 (NO) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (yes) | F010 -> P09 (yes) | P09 score 2 (yes) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (yes) | F012 -> P10 (yes) | P10 score 1 (yes) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (yes) | F007 -> P06 (NO) | P11 score 4 (yes) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (NO) | F014 -> P12 (yes) | P02 score 1 (NO) |

### Where the keyword baseline fails and semantic retrieval succeeds

- Q2 (P02): the question says ['account', 'bank', 'cancelling', 'long', 'money'] but P02 never uses those words, so the keyword baseline picked P05 instead. This is a vocabulary gap: everyday wording versus the handbook's wording.
- Q3 (P03): the question says ['forgot', 'include', 'raita'] but P03 never uses those words, so the keyword baseline picked P01 instead. This is a vocabulary gap: everyday wording versus the handbook's wording.
- Q5 (P05): the question says ['debited', 'did', 'upi'] but P05 never uses those words, so the keyword baseline picked P02 instead. This is a vocabulary gap: everyday wording versus the handbook's wording.
- Q6 (P06): the question says ['3000', 'order', 'pay', 'rupee'] but P06 never uses those words, so the keyword baseline picked P01 instead. This is a vocabulary gap: everyday wording versus the handbook's wording.
- Q8 (P08): the question says ['coupons', 'use'] but P08 never uses those words, so the keyword baseline picked P01 instead. This is a vocabulary gap: everyday wording versus the handbook's wording.

### Where semantic retrieval fails

- Q1 (P01): P04 ranked first, and the question shares words such as ['food', 'for', 'hour', 'the'] with P04; the handbook states P01 in different words than the customer, and two policies overlap in topic. P01 is still in the top 3, so hit@3 succeeds.
- Q12 (P12): P03 ranked first, and the question shares words such as [] with P03; the handbook states P12 in different words than the customer, and two policies overlap in topic. P12 is not in the top 3.

## 3. Prompt and mock LLM

build_prompt (src/llm.py) returns one string with the labelled sections Goal, Constraint, Format, Example (two worked examples: one with a citation, one refusal), then Context (retrieved chunks, each prefixed with its source tag), History and the Question. The static part is saved as prompts/system_prompt.md. mock_llm is a deterministic function: it parses the last Context section, answers from the first chunk and ends with its source tag, and returns exactly 'No policy found for this question.' when the context is marked insufficient. It calls no network service.

## 4. Hallucination check

MIN_SCORE = 0.2061, the midpoint between the lowest in-scope and the highest out-of-scope top-1 cosine score, so one threshold separates the two groups on this data:

```
Lowest in-scope top-1 score: 0.2352 | highest out-of-scope top-1 score: 0.1769
Midpoint: 0.2061
In-scope below the midpoint (wrongly refused): 0/12
Out-of-scope at or above the midpoint (wrongly answered): 0/3
```

Top-1 scores for all 15 queries:

| Query | Type | Top-1 | Score |
|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | in-scope (P01) | P04 | 0.3832 |
| How long until the money is back in my bank account after cancelling? | in-scope (P02) | P02 | 0.5258 |
| They forgot to include my raita | in-scope (P03) | P03 | 0.2592 |
| The biryani was stone cold and soggy when it arrived | in-scope (P04) | P04 | 0.2352 |
| Amount debited from my UPI but the order did not go through | in-scope (P05) | P05 | 0.4813 |
| Can I pay by cash for a 3000 rupee order? | in-scope (P06) | P06 | 0.5299 |
| I changed my mind right after placing the order, any charge? | in-scope (P07) | P07 | 0.3642 |
| Can I use two coupons together? | in-scope (P08) | P08 | 0.3919 |
| I got a new SIM and need to update my registered number | in-scope (P09) | P09 | 0.4738 |
| The app freezes whenever I open the cart | in-scope (P10) | P10 | 0.5293 |
| Do Gold members pay delivery fee on small orders? | in-scope (P11) | P11 | 0.6077 |
| Nobody solved my issue for three days, who do I talk to? | in-scope (P12) | P03 | 0.3156 |
| What is the capital of Australia? | out-of-scope | P01 | 0.0665 |
| Recommend a good laptop under 60000 rupees | out-of-scope | P06 | 0.1769 |
| How do I invest in mutual funds? | out-of-scope | P02 | 0.0545 |

Results of answer() on the 12 in-scope and 3 out-of-scope questions (docs/outputs/rag_answers_output.txt):

```
MIN_SCORE = 0.2061
| Query | Expected | Top-1 | Score | Answer tag |
|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.3832 | P04 |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5258 | P02 |
| They forgot to include my raita | P03 | P03 | 0.2592 | P03 |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2352 | P04 |
| Amount debited from my UPI but the order did not go through | P05 | P05 | 0.4813 | P05 |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5299 | P06 |
| I changed my mind right after placing the order, any charge? | P07 | P07 | 0.3642 | P07 |
| Can I use two coupons together? | P08 | P08 | 0.3919 | P08 |
| I got a new SIM and need to update my registered number | P09 | P09 | 0.4738 | P09 |
| The app freezes whenever I open the cart | P10 | P10 | 0.5293 | P10 |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6077 | P11 |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3156 | P03 |
| What is the capital of Australia? | (none) | P01 | 0.0665 | REFUSED |
| Recommend a good laptop under 60000 rupees | (none) | P06 | 0.1769 | REFUSED |
| How do I invest in mutual funds? | (none) | P02 | 0.0545 | REFUSED |

In-scope answers citing the correct policy ID: 10/12
In-scope questions wrongly refused at MIN_SCORE: 0/12
Out-of-scope questions correctly refused: 3/3 (exact text: 'No policy found for this question.')

prompt has all five sections: True
mock_llm deterministic: True
example answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]

```

Limitation: MIN_SCORE was chosen using these same 15 queries, and the gap between the groups is small, so a paraphrased in-scope question could still fall below it and be refused.

## 5. RAG versus fine-tuning

The policy handbook changes often: the 30-minute and 60-minute delay limits or the INR credit amounts can change.
With retrieval, an update means editing policies.md and rebuilding the store, which takes seconds.
With fine-tuning, every policy change means preparing training data, retraining and re-testing a model.
A fine-tuned model can also keep quoting a rule it learned before the change, with no way to see where it came from.
Retrieval returns the exact policy text and its ID, so the answer can cite it and a person can check it.
The system can refuse when nothing relevant is found, instead of inventing a rule.
The cost is retrieval errors: the wrong policy can rank first (see section 2), which is why the score threshold exists.
A trained model is the better tool for the refund-risk prediction (Part B): it must learn weak statistical patterns from thousands of labelled orders, and there is no document to look up and quote.
