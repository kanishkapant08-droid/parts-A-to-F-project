"""Ticket text cleaning and routing (Part C)."""
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_ORDER_REF = re.compile(r"order\s*#?\s*ord\d+|ord\d{3,}")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")

_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase, strip URLs/mentions/hashtags/order refs, drop punctuation and digits, tokenise."""
    s = str(s).lower()
    s = _ORDER_REF.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then remove stop words and apply Porter stemming. Returns a list of tokens."""
    tokens = [t for t in clean_text(s) if t not in ENGLISH_STOP_WORDS]
    return [_stemmer.stem(t) for t in tokens]


def preprocess_to_string(s):
    """preprocess() joined into one string, for vectorisers."""
    return " ".join(preprocess(s))


def tfidf_manual(corpus, doc_index, term):
    """TF = count(term in doc) / total terms in doc; IDF = ln(N / docs containing term); returns TF * IDF.
    corpus is a list of token lists (e.g. preprocess() output for each ticket)."""
    import math

    doc = corpus[doc_index]
    if not doc:
        return 0.0
    tf = doc.count(term) / len(doc)
    docs_with_term = sum(1 for d in corpus if term in d)
    if docs_with_term == 0:
        return 0.0
    return tf * math.log(len(corpus) / docs_with_term)


def get_ticket_split(path="data/raw/tickets.csv"):
    """80/20 split of tickets, stratified on category, random_state=42 (shared by both classifiers)."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(path)
    train, test = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["category"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


_ROUTER = {}


def classify_ticket(text):
    """Route a ticket with the MLP classifier. Returns (category, confidence)."""
    import json

    import torch

    from src.embeddings import embed_texts
    from src.train_mlp import TicketMLP, light_clean

    if "model" not in _ROUTER:
        with open("models/ticket_labels.json") as f:
            labels = json.load(f)
        model = TicketMLP(n_out=len(labels))
        model.load_state_dict(torch.load("models/ticket_mlp_v1.pt"))
        model.eval()
        _ROUTER["model"], _ROUTER["labels"] = model, labels
    x = torch.tensor(embed_texts([light_clean(text)]))
    with torch.no_grad():
        probs = torch.softmax(_ROUTER["model"](x), dim=1)[0]
    i = int(probs.argmax())
    return _ROUTER["labels"][i], float(probs[i])


_ROUTER = {}


def classify_ticket(text):
    """Route a ticket with the MLP classifier. Returns (category, confidence)."""
    import json

    import torch

    from src.embeddings import embed_texts
    from src.train_mlp import TicketMLP, light_clean

    if "model" not in _ROUTER:
        with open("models/ticket_labels.json") as f:
            labels = json.load(f)
        model = TicketMLP(n_out=len(labels))
        model.load_state_dict(torch.load("models/ticket_mlp_v1.pt"))
        model.eval()
        _ROUTER["model"], _ROUTER["labels"] = model, labels
    x = torch.tensor(embed_texts([light_clean(text)]))
    with torch.no_grad():
        probs = torch.softmax(_ROUTER["model"](x), dim=1)[0]
    i = int(probs.argmax())
    return _ROUTER["labels"][i], float(probs[i])
