"""Native Hindi RAG vs. translate-then-retrieve, for Hindi question answering."""

from .config import *          # noqa: F401,F403
from .data import load_squad_style, align_parallel_passages          # noqa: F401
from .corpus import chunk_text, build_corpus, load_wikipedia         # noqa: F401
from .retrieval import (Retriever, hindi_tokenize, minmax, build_context,   # noqa: F401
                        recall_at_k, reciprocal_rank)
from .metrics import normalize_answer, exact_match, token_f1         # noqa: F401
from .generation import make_groq_generator, clean_answer            # noqa: F401
from .translation import make_opus_translator                        # noqa: F401
from .pipelines import native_pipeline, translate_pipeline           # noqa: F401
from .evaluation import evaluate, summarise, correlation_report      # noqa: F401
from .human_eval import export_human_eval, score_human_eval          # noqa: F401

__version__ = "0.1.0"
