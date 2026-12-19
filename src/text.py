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
