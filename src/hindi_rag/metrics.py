"""Answer-correctness metrics with Devanagari-aware normalisation.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import re
import unicodedata
from collections import Counter

_DEVANAGARI_PUNCT = "\u0964\u0965"  # danda, double danda


def normalize_answer(s):
    """SQuAD-style normalisation adapted for Devanagari.

    Lowercases, strips ASCII and Devanagari punctuation, drops English articles,
    applies Unicode NFC so visually identical Devanagari strings compare equal,
    and collapses whitespace.
    """
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s
                if not unicodedata.category(ch).startswith("P")
                and ch not in _DEVANAGARI_PUNCT)
    return re.sub(r"\s+", " ", s).strip()


def exact_match(prediction, ground_truth):
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def token_f1(prediction, ground_truth):
    """Token-level F1. Guards the division by zero that crashed the old version
    whenever the model returned an empty string."""
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(ground_truth).split()
    if not pred or not gold:
        return float(pred == gold)
    common = Counter(pred) & Counter(gold)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred)
    recall = n_same / len(gold)
    return 2 * precision * recall / (precision + recall)
