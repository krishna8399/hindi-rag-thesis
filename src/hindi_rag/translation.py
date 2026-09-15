"""Helsinki-NLP OPUS-MT translation, both directions.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

from .config import OPUS_MODELS


def make_opus_translator(direction, device=None, batch_size=16):
    """Helsinki-NLP OPUS-MT. Deterministic (beam search), local, no API quota."""
    from transformers import MarianMTModel, MarianTokenizer
    import torch

    name = OPUS_MODELS[direction]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name).to(device).eval()

    def translate(texts):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        out = []
        for i in range(0, len(batch), batch_size):
            chunk = [t if t.strip() else " " for t in batch[i:i + batch_size]]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=512).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, num_beams=4, max_length=512)
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        return out[0] if single else out

    return translate
