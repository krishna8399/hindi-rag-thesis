"""The two competing RAG pipelines.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

from .config import TOP_K
from .generation import clean_answer
from .retrieval import build_context


def native_pipeline(question_hi, retriever_hi, generate, top_k=TOP_K):
    retrieved = retriever_hi.retrieve(question_hi, top_k=top_k)
    context = build_context(retrieved)
    answer = clean_answer(generate(question_hi, context, lang="hi"))
    return {"pipeline": "native", "question_hi": question_hi,
            "retrieved": retrieved, "context": context, "answer_hi": answer}


def translate_pipeline(question_hi, retriever_en, generate, hi2en, en2hi, top_k=TOP_K):
    question_en = hi2en(question_hi)
    retrieved = retriever_en.retrieve(question_en, top_k=top_k)
    context_en = build_context(retrieved)
    answer_en = clean_answer(generate(question_en, context_en, lang="en"))
    answer_hi = clean_answer(en2hi(answer_en)) if answer_en else ""
    return {"pipeline": "translate", "question_hi": question_hi,
            "question_en": question_en, "retrieved": retrieved,
            "context": context_en, "answer_en": answer_en, "answer_hi": answer_hi}
