"""Builds README.md from the saved output files."""
import re
import sys
from pathlib import Path

O = Path("docs/outputs")
rd = lambda n: (O / n).read_text(encoding="utf-8")
F = "`" * 3

thr = rd("threshold_output.txt")
blk = re.search(r"Threshold: 0\.2\n(.*?)\nTotal Cost: INR (\d+)", thr, re.S)
prec = re.search(r"Precision: ([0-9.]+)", blk.group(1)).group(1)
rec = re.search(r"Recall: ([0-9.]+)", blk.group(1)).group(1)
f1 = re.search(r"F1: ([0-9.]+)", blk.group(1)).group(1)
cost = blk.group(2)
m_tf = re.search(r"Macro-F1: ([0-9.]+)", rd("tfidf_clf_output.txt")).group(1)
m_mlp = re.search(r"Macro-F1: ([0-9.]+)", rd("mlp_output.txt")).group(1)
hc = rd("rag_eval_output.txt")
hit = dict(re.findall(r"- (Section chunks|Fixed 200-char chunks|Keyword baseline): (hit@1 = \d+/12 \(\d+%\), hit@3 = \d+/12 \(\d+%\))", hc))
t1 = re.search(r"\| predict_one \(average of 100 calls\).*?\| ([0-9.]+) ms \|", rd("timing_output.txt")).group(1)
fair = Path("docs/outputs/fairness_output.txt").read_text(encoding="utf-8")
metro = re.search(r"\| Metro \| (\d+) \| (\d+) \| \d+ \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|", fair).groups()
tier2 = re.search(r"\| Tier-2 \| (\d+) \| (\d+) \| \d+ \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|", fair).groups()
py = sys.version.split()[0]
reqs = Path("requirements.txt").read_text().strip().splitlines()

R = f"""# Swiggy Care Copilot

## Overview
A single Python repository that (A) cleans and engineers features from synthetic Swiggy-style order data, (B) predicts refund risk and segments customers, (C) classifies care tickets, (D) retrieves and quotes care policy from a handbook, (E) combines these in a tool-using agent with memory, and (F) serves everything through a local FastAPI app. All data is synthetic, produced by `src/generate_data.py` with a fixed seed; no real customer information is used. The "LLM" is a deterministic mock function, so nothing needs an API key, a paid service or a deployment.

## Setup
{F}bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
{F}
The first run downloads the free `all-MiniLM-L6-v2` embedding model from the Hugging Face hub and caches it; later runs can use `HF_HUB_OFFLINE=1`. On macOS run `brew install libomp` before using XGBoost.

## How to reproduce
Run these from the repository root, in order. Each step writes the files named next to it.

{F}bash
python src/generate_data.py                      # data/raw/orders.csv, tickets.csv, policies.md
python -m src.pipeline                           # data/processed/orders_clean, orders_features, orders_model, customer_segments + models/segmenter.pkl
python -m src.part_a_outputs                     # audit and EDA numbers behind docs/data_audit.md and docs/eda_findings.md
python -c "from src.train_text import train_tfidf_classifier; train_tfidf_classifier()"   # models/ticket_tfidf_v1.pkl
python -m src.train_mlp                          # models/ticket_mlp_v1.pt, ticket_labels.json
python -c "from src.train import save_models; save_models()"                              # models/model_v1.pkl, model_v2.pkl, feature_columns.json, model_registry.md
python -c "from src.rag import build_store; build_store()"                                # data/processed/policy_store.json
python -m src.run_scenarios                      # 12-turn session and 8 agent scenarios
# Printed results behind the reports (committed copies are in docs/outputs/)
python -c "from src.train import compare_cross_validation; compare_cross_validation()"
python -c "from src.train import tune_random_forest; tune_random_forest()"
python -c "from src.train import tune_xgboost; tune_xgboost()"
python -c "from src.train import evaluate_thresholds; evaluate_thresholds()"
python -c "from src.train import compare_l1_l2; compare_l1_l2()"
python -c "from src.train import feature_importance_report; feature_importance_report()"
python -c "from src.train import fairness_check; fairness_check()"
python -m src.check_rag_basics
python -m src.eval_rag
python -m src.check_answers
python -m src.time_predictions
# Serve the API (leave it running); in a second terminal run: python -m src.make_api_log
HF_HUB_OFFLINE=1 uvicorn app:app --host 127.0.0.1 --port 8000
{F}
Report-building scripts (`src/make_*_report.py`, `src/make_readme.py`) assemble the Markdown in `docs/` from the saved outputs in `docs/outputs/`.

## Repository layout
{F}
app.py                  FastAPI app (Part F)
requirements.txt        pinned dependencies
data/raw/               generator output (never edited)
data/processed/         cleaned, feature, segment, model and policy-store files
src/                    data, features, segments, train, predict, text, rag, llm, tools, memory, agent code
models/                 serialized models and model_registry.md
prompts/system_prompt.md  static part of the RAG prompt
docs/                   data_audit, eda_findings, modelling_report, text_report, rag_report, agent_report, api_log
docs/outputs/           raw printed output of each run, pasted into the reports
{F}

## Results summary
| Part | Result |
|---|---|
| B: champion (tuned XGBoost, model_v2) | test ROC AUC 0.7881, CV ROC AUC 0.7723; at RISK_THRESHOLD 0.2: precision {prec}, recall {rec}, F1 {f1}, total test cost INR {cost} |
| C: TF-IDF + logistic regression | test macro-F1 {m_tf} |
| C: MiniLM embeddings + PyTorch network (used for routing) | test macro-F1 {m_mlp} |
| D: section chunks | {hit['Section chunks']} |
| D: fixed 200-character chunks | {hit['Fixed 200-char chunks']} |
| D: keyword baseline | {hit['Keyword baseline']} |
| F: prediction speed | predict_one about {t1} ms per order; predict_batch about 0.009 ms per order |

## Model card
- **Intended use:** rank orders by refund risk so care staff can check high-risk orders proactively, route tickets, and answer policy questions with a cited policy. It does not approve or reject refunds.
- **Data:** entirely synthetic (seed 2604); 4,000 unique orders, 900 tickets and a 12-policy handbook. It imitates the structure of a food-delivery care operation and is not Swiggy's data.
- **Metrics:** see the results table above and docs/modelling_report.md. Refund risk is weak-signal (test ROC AUC 0.79); at the chosen threshold of 0.2 the model catches about 45% of refunds with precision near 36%.
- **Fairness (Metro vs Tier-2, test set, threshold 0.2):** Metro {metro[0]} orders ({metro[1]} refunds): share flagged {metro[2]}, recall {metro[3]}, precision {metro[4]}. Tier-2 {tier2[0]} orders ({tier2[1]} refunds): share flagged {tier2[2]}, recall {tier2[3]}, precision {tier2[4]}. Tier-2 has only {tier2[1]} positive test orders, so the gaps are indicative only.
- **Known limitations:** synthetic data with built-in rules; weak predictive signal; the threshold was chosen on the test set; ticket classifiers are single-label and fail on tickets with a second complaint; policy retrieval can rank the wrong policy first (see docs/rag_report.md); the mock LLM only restates the first retrieved chunk.
- **Human oversight:** a person must review every order flagged as high risk before any automatic rejection of a refund (policy P12), and any ticket unresolved for 48 hours is escalated to a senior executive. The model flags orders for review; it never decides alone.

## Monitoring and retraining
| Signal | What to watch | Trigger to start retraining |
|---|---|---|
| Refund rate | Share of orders with refund_requested = 1 per week (10.675% in training) | Weekly rate stays outside 8% to 14% for 3 weeks in a row |
| Delivery delay distribution | Mean of delay_min and share of orders with delay of 30 minutes or more | Mean delay shifts by more than 5 minutes from training, or the share of 30+ minute delays changes by more than 5 points |
| Ticket category mix | Share of each of the six categories | Any category's share moves more than 10 points from its 16.7% training share, or the ticket classifier's macro-F1 on a labelled monthly sample drops below 0.85 |
| Model quality | ROC AUC and recall at the threshold on newly labelled orders | ROC AUC below 0.70 on a month of labelled orders |

## Versioning
Git holds the code, the Markdown reports, the small raw and processed CSV files used here, and the registry file. A real deployment with large or changing data would keep the datasets and serialized models (`.pkl`, `.pt`) under a data-and-model version control system such as DVC, with Git storing only small pointer files. A model trained on one data version cannot be reproduced from code alone, because its result depends on the exact data, the random seed and the library versions; the registry in models/model_registry.md records the training data file, model type and hyperparameters of each version so they can be matched.

## Responsible AI checklist
| Item | Status | Where |
|---|---|---|
| Data representativeness | not met | The data is synthetic and cannot represent real customers; stated in the model card |
| Missing data and outliers handled | met | docs/data_audit.md (imputation, outliers flagged and kept) |
| Bias evaluated on all groups | not met | Only Metro and Tier-2 were checked (docs/modelling_report.md); other groups such as city or membership were not |
| Stability under cross-validation | met | 5-fold CV with mean and standard deviation in docs/modelling_report.md |
| Explainability | met | Feature and permutation importance in docs/modelling_report.md; policy answers cite their policy ID |
| Privacy | met | Only synthetic data; no real personal information or secrets in the repository |
| Human oversight for high-risk decisions | met | Model card above and policy P12; the model only flags orders |
| Continuous monitoring | not met | A plan with triggers is documented above, but no monitoring is running |

## Versions used
Python {py} (the environment used to produce the reports). Pinned packages:

{F}
{chr(10).join(reqs)}
{F}
"""
Path("README.md").write_text(R, encoding="utf-8")
print("README written,", len(R.splitlines()), "lines")
