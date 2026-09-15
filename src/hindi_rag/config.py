"""Experiment configuration.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

SEED = 42
TOP_K = 5                    # retrieval depth, identical for BOTH pipelines
BM25_WEIGHT = 0.4            # dense retrieval gets 1 - BM25_WEIGHT = 0.6
TEMPERATURE = 0.0            # deterministic: extractive QA + reproducibility
MAX_TOKENS = 128
CONTEXT_CHAR_LIMIT = 6000
CORPUS_SIZE = 5000
GROQ_MODEL = "llama-3.3-70b-versatile"
EMBED_MODEL = "intfloat/multilingual-e5-base"
OPUS_MODELS = {
    "hi-en": "Helsinki-NLP/opus-mt-hi-en",
    "en-hi": "Helsinki-NLP/opus-mt-en-hi",
}

# RQ2: the hypothesis pre-registered in the May 2026 exposé.
RQ2_RHO_THRESHOLD = 0.30
