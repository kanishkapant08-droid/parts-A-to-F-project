"""Conversation memory (Part E): buffer, key facts, vector memory and a context-window guard."""
import re

import numpy as np

from src.embeddings import embed_texts
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

_NAME = re.compile(r"\b(?:i am|my name is)\s+([A-Za-z]+)", re.I)
_CITY = re.compile(r"\bfrom\s+([A-Za-z]+)", re.I)
_ORDER = re.compile(r"\bORD\d{6}\b", re.I)
_STOP_NAMES = {"not", "very", "so", "still", "also", "just", "waiting", "sorry", "unable", "having", "here"}


def tokens(text):
    return len(str(text).split())


class Memory:
    def __init__(self):
        self.buffer = []        # every turn: {"role": "user"|"AI", "text": ...}
        self.facts = {}         # name, city, last_order_id
        self.vectors = []       # [(turn_number, text, vector)] for user turns
        self.turn = 0

    def add_user(self, text):
        """Record a user turn: buffer, key facts and vector memory."""
        self.turn += 1
        self.buffer.append({"role": "user", "text": text})
        m = _NAME.search(text)
        if m and m.group(1).lower() not in _STOP_NAMES:
            self.facts["name"] = m.group(1).capitalize()
        m = _CITY.search(text)
        if m:
            self.facts["city"] = m.group(1).capitalize()
        orders = _ORDER.findall(text)
        if orders:
            self.facts["last_order_id"] = orders[-1].upper()
        vec = embed_texts([text])[0]
        self.vectors.append((self.turn, text, vec))
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def facts_summary(self):
        name = self.facts.get("name", "unknown")
        city = self.facts.get("city", "unknown")
        order = self.facts.get("last_order_id", "none")
        return f"Customer name: {name}. City: {city}. Last order mentioned: {order}."

    def history_for_prompt(self):
        """Most recent turns that fit within MAX_CONTEXT_TOKENS; older turns are dropped from this view only."""
        kept, total = [], 0
        for t in reversed(self.buffer):
            n = tokens(t["text"])
            if total + n > MAX_CONTEXT_TOKENS:
                break
            kept.append(t)
            total += n
        return list(reversed(kept))

    def buffer_tokens(self):
        return sum(tokens(t["text"]) for t in self.history_for_prompt())

    def dropped_from_view(self):
        return len(self.buffer) - len(self.history_for_prompt())

    def recall(self, query, k=2, exclude_turn=None):
        """k most similar past user turns by cosine similarity: [(turn_number, text, score)]."""
        q = embed_texts([query])[0]
        scored = [(n, t, cosine_sim(q, v)) for n, t, v in self.vectors if n != exclude_turn]
        scored.sort(key=lambda x: -x[2])
        return scored[:k]