"""Extractive answer generation via the Groq API.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import re

from .config import CONTEXT_CHAR_LIMIT, MAX_TOKENS, TEMPERATURE

PROMPT_HI = """आप एक निष्कर्षण-आधारित प्रश्नोत्तर प्रणाली हैं।

संदर्भ:
{context}

प्रश्न: {question}

निर्देश: केवल संदर्भ के आधार पर उत्तर दें। उत्तर संदर्भ से लिया गया सबसे छोटा सटीक अंश होना चाहिए। कोई व्याख्या, पूर्ण वाक्य या अतिरिक्त शब्द न जोड़ें। यदि उत्तर संदर्भ में नहीं है, तो लिखें: अज्ञात

उत्तर:"""

PROMPT_EN = """You are an extractive question answering system.

Context:
{context}

Question: {question}

Instructions: Answer using the context only. The answer must be the shortest exact span copied from the context. Do not explain, do not write a full sentence, do not add any extra words. If the answer is not in the context, write: unknown

Answer:"""


def make_groq_generator(client, model="llama-3.3-70b-versatile",
                        temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                        max_retries=5):
    """Groq generation with exponential backoff on rate limits."""
    import time

    def generate(question, context, lang="hi"):
        prompt = (PROMPT_HI if lang == "hi" else PROMPT_EN).format(
            context=context[:CONTEXT_CHAR_LIMIT], question=question)
        delay = 2.0
        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=model, temperature=temperature, max_tokens=max_tokens)
                return resp.choices[0].message.content.strip()
            except Exception as exc:                     # noqa: BLE001
                if attempt == max_retries - 1:
                    print(f"  generation failed after {max_retries} tries: {exc}")
                    return ""
                time.sleep(delay)
                delay *= 2
        return ""

    return generate


def clean_answer(text):
    """Strip the preamble instruction-tuned models add despite being told not to."""
    if not text:
        return ""
    text = text.strip().split("\n")[0].strip()
    text = re.sub(r"^(उत्तर|answer)\s*[:：]\s*", "", text, flags=re.I)
    return text.strip().strip('"“”')
