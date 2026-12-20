"""Policy retrieval (Part D): chunkers, cosine similarity, vector store and retrieve."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
STORE_PATH = ROOT / "data" / "processed" / "policy_store.json"
_HEADING = re.compile(r"^## (P\d{2}) - (.+)$", re.M)


def load_policies(path=POLICY_PATH):
    return Path(path).read_text(encoding="utf-8")


def section_chunker(text):
    """One chunk per policy section (P01..P12); keeps the policy ID and character offsets."""
    matches = list(_HEADING.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        chunks.append({
            "id": m.group(1),
            "title": m.group(2),
            "text": f"{m.group(1)} - {m.group(2)}. {body}",
            "start": m.start(),
            "end": end,
        })
    return chunks


def fixed_chunker(text, size=200):
    """Cut the whole handbook into chunks of `size` characters."""
    return [
        {"id": f"F{i // size:03d}", "text": text[i:i + size],
         "start": i, "end": min(i + size, len(text))}
        for i in range(0, len(text), size)
    ]


def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_store(path=STORE_PATH):
    """Embed the 12 section chunks and save id, text and vector as a plain JSON file."""
    from src.embeddings import embed_texts

    chunks = section_chunker(load_policies())
    vecs = embed_texts([c["text"] for c in chunks])
    assert vecs.shape == (len(chunks), 384)
    store = [{"id": c["id"], "text": c["text"], "vector": v.tolist()}
             for c, v in zip(chunks, vecs)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(store), encoding="utf-8")
    return store


_STORE = {}


def load_store(path=STORE_PATH):
    key = str(path)
    if key not in _STORE:
        _STORE[key] = json.loads(Path(path).read_text(encoding="utf-8"))
    return _STORE[key]


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity, highest score first."""
    from src.embeddings import embed_texts

    if store is None:
        store = load_store()
    q = embed_texts([query])[0]
    scored = [{"id": e["id"], "text": e["text"], "score": cosine_sim(q, e["vector"])}
              for e in store]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]