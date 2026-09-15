"""Retrieval-corpus construction: gold passages + real Wikipedia.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import random
import re

from .config import SEED


def chunk_text(text, target=700, overlap=100):
    """Split long Wikipedia text into passages of roughly `target` characters."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= target:
        return [text] if text else []
    out, start = [], 0
    while start < len(text):
        end = min(start + target, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + target // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def build_corpus(gold_passages, distractor_passages, target_size=5000, seed=SEED):
    """Gold evaluation passages + real Wikipedia distractors, de-duplicated.

    Gold passages are ALWAYS included, so every evaluation question has exactly
    one known-relevant document in the corpus. Distractors are sampled up to
    `target_size` to make retrieval non-trivial.
    """
    rng = random.Random(seed)
    seen = {p["text"] for p in gold_passages}
    pool = [p for p in distractor_passages if p["text"] not in seen]
    rng.shuffle(pool)
    n_needed = max(0, target_size - len(gold_passages))
    corpus = list(gold_passages) + pool[:n_needed]
    for i, doc in enumerate(corpus):
        doc.setdefault("title", "")
        doc["idx"] = i
    return corpus


def load_wikipedia(lang, n_articles=1200, target_passages=4000):
    """Stream Wikipedia from HuggingFace and chunk it into retrieval passages."""
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                      split="train", streaming=True)
    out = []
    for i, article in enumerate(ds):
        if i >= n_articles or len(out) >= target_passages:
            break
        for j, piece in enumerate(chunk_text(article.get("text", ""))):
            out.append({"id": f"wiki_{lang}_{i}_{j}", "text": piece,
                        "title": article.get("title", "")})
    return out
