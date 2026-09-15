"""BM25, dense and hybrid retrieval, plus Recall@5 and MRR.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import re

import numpy as np

from .config import BM25_WEIGHT, CONTEXT_CHAR_LIMIT, TOP_K


def hindi_tokenize(text):
    """Whitespace + punctuation-aware tokenizer.

    Still surface-form only, which is exactly the morphological limitation the
    thesis argues about -- but it no longer glues punctuation onto tokens.
    """
    text = text.replace("।", " ").replace("॥", " ")
    return re.findall(r"[\wऀ-ॿ]+", text.lower())


def minmax(scores):
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi - lo < 1e-12:
        return np.zeros_like(scores, dtype=float)
    return (scores - lo) / (hi - lo)


class Retriever:
    """BM25 + dense + min-max-normalised weighted hybrid over ONE corpus.

    Two bugs from the old notebook are fixed here:
      1. results carry the passage TEXT and id, not just the title, so the
         generator actually receives evidence;
      2. hybrid fusion min-max normalises each score family first. BM25 scores
         are unbounded (0-30+) and cosine similarity is 0-1, so the old raw
         weighted sum was ~100% BM25 regardless of the 0.4/0.6 weights.
    """

    def __init__(self, corpus, embedder=None, bm25_cls=None, batch_size=32, verbose=True):
        self.corpus = corpus
        self.texts = [d["text"] for d in corpus]
        self.embedder = embedder
        if bm25_cls is None:
            from rank_bm25 import BM25Okapi as bm25_cls
        self.bm25 = bm25_cls([hindi_tokenize(t) for t in self.texts])
        self.emb = None
        if embedder is not None:
            if verbose:
                print(f"Embedding {len(self.texts)} passages ...")
            self.emb = embedder.encode(
                [f"passage: {t}" for t in self.texts],
                batch_size=batch_size, show_progress_bar=verbose,
                normalize_embeddings=True, convert_to_numpy=True)

    def _pack(self, idxs, scores):
        return [{"rank": r + 1, "score": float(scores[i]), "id": self.corpus[i]["id"],
                 "text": self.corpus[i]["text"], "title": self.corpus[i].get("title", "")}
                for r, i in enumerate(idxs)]

    def bm25_scores(self, query):
        return np.asarray(self.bm25.get_scores(hindi_tokenize(query)), dtype=float)

    def dense_scores(self, query):
        if self.emb is None:
            raise RuntimeError("No embedder configured")
        q = self.embedder.encode([f"query: {query}"], normalize_embeddings=True,
                                 convert_to_numpy=True)
        return (self.emb @ q[0]).astype(float)

    def retrieve(self, query, top_k=TOP_K, mode="hybrid", bm25_weight=BM25_WEIGHT):
        if mode == "bm25":
            s = self.bm25_scores(query)
        elif mode == "dense":
            s = self.dense_scores(query)
        elif mode == "hybrid":
            s = bm25_weight * minmax(self.bm25_scores(query)) + \
                (1 - bm25_weight) * minmax(self.dense_scores(query))
        else:
            raise ValueError(mode)
        idxs = np.argsort(s)[::-1][:top_k]
        return self._pack(idxs, s)


def recall_at_k(retrieved, gold_passage_id, k=TOP_K):
    return float(any(r["id"] == gold_passage_id for r in retrieved[:k]))


def reciprocal_rank(retrieved, gold_passage_id):
    for r in retrieved:
        if r["id"] == gold_passage_id:
            return 1.0 / r["rank"]
    return 0.0


def build_context(retrieved, char_limit=CONTEXT_CHAR_LIMIT):
    """Concatenate retrieved passage TEXT into the generation prompt."""
    parts, total = [], 0
    for r in retrieved:
        piece = r["text"].strip()
        if total + len(piece) > char_limit:
            piece = piece[: max(0, char_limit - total)]
        if piece:
            parts.append(piece)
            total += len(piece)
        if total >= char_limit:
            break
    return "\n\n".join(parts)
