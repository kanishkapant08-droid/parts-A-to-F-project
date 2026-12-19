"""Sentence-embedding helper (all-MiniLM-L6-v2), shared by Parts C, D and E."""
from functools import lru_cache

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts):
    """Encode a list of strings into an (n, 384) float array."""
    emb = get_embedder().encode(
        list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True
    )
    assert emb.shape[1] == 384, f"expected 384 columns, got {emb.shape[1]}"
    return emb.astype(np.float32)
