"""Builds docs/text_report.md from the saved Part C output files."""
import re
from pathlib import Path

O = Path("docs/outputs")
def rd(n): return (O / n).read_text(encoding="utf-8")
clean, feats, tf, mlp, cmp_ = (rd(n) for n in [
    "clean_text_output.txt", "text_features_output.txt", "tfidf_clf_output.txt",
    "mlp_output.txt", "compare_output.txt"])
F = "`" * 3

def macro(t): return re.search(r"Macro-F1: ([0-9.]+)", t).group(1)

def parse(block):
    rows = []
    for l in block.splitlines():
        if l.startswith("- T"):
            p = l[2:].split(" | ", 4)
            rows.append(dict(id=p[0], true=p[1][5:], pred=p[2][5:], text=p[4]))
    return rows

head = cmp_.split("MLP errors:")[0].strip()
parts = cmp_.split("MLP errors:")[1].split("TF-IDF errors:")
mlp_err, tf_err = parse(parts[0]), parse(parts[1])
rows = [dict(e, by="MiniLM + MLP") for e in mlp_err]
seen = {e["id"] for e in rows}
for e in tf_err:
    if len(rows) >= 6:
        break
    if e["id"] not in seen:
        rows.append(dict(e, by="TF-IDF + LR"))

def cause(e):
    if ", also" in e["text"].lower():
        return (f"Second distracting complaint: the clause after 'also' belongs to another "
                f"category and pulled the prediction toward {e['pred']}.")
    return "Ambiguous wording with vocabulary overlap between categories."

diffs = re.findall(r"^\s+(\w+)\s+stem=(\S+)\s+lemma=(\S+)", feats, re.M)[:3]
loss = dict(re.findall(r"\| (10|100|200) \| ([0-9.]+) \|", mlp))
tra, tea = re.search(r"Train accuracy: ([0-9.]+) \| Test accuracy: ([0-9.]+)", mlp).groups()
m1, m2 = macro(tf), macro(mlp)

L = ["# Text report (Part C)", "",
 "## 1. Text cleaning",
 "`clean_text` lowercases, removes web addresses, mentions, order references and hashtags with regular expressions "
 "(order references first, so '#ORD...' does not leave a stray word), removes punctuation and digits, and splits into words. "
 "`preprocess` also removes stop words (scikit-learn's English list) and applies Porter stemming.", "",
 "Output of the check on all 900 tickets and five original tickets next to their cleaned form "
 "(docs/outputs/clean_text_output.txt):", "", F, clean.strip(), F, "",
 "### Stemming versus lemmatization", "",
 "Three words from this corpus where the two techniques differ:", "",
 "| Word | Porter stem (chosen) | WordNet lemma |", "|---|---|---|"]
L += [f"| {w} | {s} | {l} |" for w, s, l in diffs]
L += ["",
 "I chose **Porter stemming**. For routing, only matching word families matters (delayed, delays and delay must all count "
 "as the same signal), and stems do that without part-of-speech tags and very quickly. The stems are not always real words, "
 "but a classifier never needs to read them, whereas lemmatization often leaves inflected forms apart.", "",
 "## 2. Bag of Words, TF-IDF, class balance and tfidf_manual", "",
 "Output of docs/outputs/text_features_output.txt: class balance (150 tickets per category), the two matrices, "
 "and the step-by-step TF-IDF arithmetic. `tfidf_manual` follows the stated formulas "
 "(TF = count / total terms, IDF = natural log of total documents / documents containing the term); the value it returns "
 "is printed under the arithmetic.", "", F, feats.strip(), F, "",
 "## 3. Classifier 1: TF-IDF + logistic regression", "",
 "80/20 split stratified on category, random_state=42; the TF-IDF vectoriser is part of the pipeline and fitted on training "
 f"tickets only. Test macro-F1 = **{m1}**. Saved as models/ticket_tfidf_v1.pkl.", "", F, tf.strip(), F, "",
 "## 4. Classifier 2: MiniLM embeddings + PyTorch network", "",
 "Lightly cleaned (not stemmed) tickets are encoded with all-MiniLM-L6-v2 (384 columns, asserted in code). "
 "Network: Linear(384,128), ReLU, Dropout(0.3), Linear(128,6); nn.CrossEntropyLoss on raw logits; AdamW, learning rate 0.01; "
 "200 epochs with the five-step loop (zero_grad, forward, loss, backward, step). Regularization: dropout (stops hidden units "
 "co-adapting) and weight decay 1e-4 (keeps weights small). Evaluation uses model.eval() and torch.no_grad(). "
 f"Test macro-F1 = **{m2}**. Weights saved as models/ticket_mlp_v1.pt.", "", F, mlp.strip(), F, "",
 f"Overfitting: training loss falls from {loss.get('10','?')} at epoch 10 to {loss.get('100','?')} at epoch 100 and "
 f"{loss.get('200','?')} at epoch 200, and training accuracy is {tra} against {tea} on the test set. The network has "
 "essentially memorised the training tickets, but the small train-test gap shows the overfitting is mild, thanks to "
 "dropout, weight decay and the strong signal in the embeddings.", "",
 "## 5. Comparison and error analysis", "", head, "",
 "Wrong test predictions (the better classifier's errors first, then the other classifier's):", "",
 "| Ticket | Text | True | Predicted | Made by | Likely cause |", "|---|---|---|---|---|---|"]
L += [f"| {e['id']} | {e['text']} | {e['true']} | {e['pred']} | {e['by']} | {cause(e)} |" for e in rows]
L += ["",
 f"**Choice for routing (Parts E and F): MiniLM + MLP**, because its test macro-F1 ({m2}) is higher than TF-IDF + logistic "
 f"regression ({m1}) and it makes fewer errors; it understands meaning ('late' and 'delayed') rather than only matching "
 "words. `classify_ticket(text)` in src/text.py returns (category, confidence) with this model.",
 "Both classifiers fail mostly on tickets with a second complaint, which no single-label router can resolve; "
 "Part E handles this by using the order ID and tools, and by showing the confidence."]
Path("docs/text_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("written, lines:", len(L), "| error rows:", len(rows))
