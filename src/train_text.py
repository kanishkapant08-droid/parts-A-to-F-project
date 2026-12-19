"""Part C: ticket classifiers (TF-IDF + logistic regression, then the MLP)."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from src.text import get_ticket_split, preprocess


def print_report(y_true, y_pred, labels):
    print(classification_report(y_true, y_pred, labels=labels, digits=4))
    print("Macro-F1:", round(f1_score(y_true, y_pred, average="macro"), 4))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("\nConfusion matrix (rows = true, columns = predicted):\n")
    print("| true \\ pred | " + " | ".join(labels) + " | row total |")
    print("|---|" + "---|" * (len(labels) + 1))
    for lab, row in zip(labels, cm):
        print(f"| {lab} | " + " | ".join(str(v) for v in row) + f" | {row.sum()} |")


def train_tfidf_classifier():
    train, test = get_ticket_split()
    labels = sorted(train["category"].unique())
    print("train:", len(train), "test:", len(test))
    print("test class counts:", test["category"].value_counts().to_dict())

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=preprocess)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(train["ticket_text"], train["category"])
    pred = pipe.predict(test["ticket_text"])

    print_report(test["category"], pred, labels)
    joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")

    out = test.copy()
    out["pred_tfidf"] = pred
    out["conf_tfidf"] = pipe.predict_proba(test["ticket_text"]).max(axis=1)
    out.to_csv("data/processed/ticket_preds_tfidf.csv", index=False)
    print("\nSaved models/ticket_tfidf_v1.pkl and data/processed/ticket_preds_tfidf.csv")
    return pipe
