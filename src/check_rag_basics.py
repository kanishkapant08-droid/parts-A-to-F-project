"""Part D checks: chunk counts, mid-word chunks, cosine_sim vs sklearn, retrieve ordering."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings import embed_texts
from src.rag import load_policies, section_chunker, fixed_chunker, cosine_sim, retrieve

text = load_policies()
sec, fix = section_chunker(text), fixed_chunker(text, 200)
print("section chunks:", len(sec), "| IDs:", [c["id"] for c in sec])
print("fixed-size (200 chars) chunks:", len(fix), "| handbook length:", len(text))


def midword(c):
    s, e = c["start"], c["end"]
    starts = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
    ends = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
    return starts or ends


print("\nThree fixed-size chunks that begin or end in the middle of a word:")
shown = 0
for c in fix:
    if midword(c) and shown < 3:
        print(f"- {c['id']}: {c['text']!r}")
        shown += 1

Es = embed_texts([c["text"] for c in sec])
Ef = embed_texts([c["text"] for c in fix])
print("\nembedding shapes: section", Es.shape, "| fixed", Ef.shape)
assert Es.shape[1] == 384 and Ef.shape[1] == 384

rng = np.random.default_rng(42)
diffs = []
for _ in range(30):
    i, j = rng.integers(0, len(Ef), 2)
    a, b = Ef[i].astype(float), Ef[j].astype(float)
    ref = cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0]
    diffs.append(abs(cosine_sim(a, b) - ref))
print("cosine_sim vs sklearn on 30 pairs, largest abs difference:", max(diffs))
assert max(diffs) < 1e-6

res = retrieve("My food reached after an hour, do I get anything for the wait?", k=3)
print("retrieve sorted descending:", all(res[i]["score"] >= res[i + 1]["score"] for i in range(2)))
for r in res:
    print(f"  {r['id']}  {r['score']:.4f}")