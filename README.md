# Evaluating RAG for Hindi Question Answering

Native Hindi RAG vs. translate-then-retrieve, on XQuAD-Hindi.

M.Sc. Artificial Intelligence thesis — Krishna Singh, IU International University of Applied
Sciences. Supervisor: Prof. Dr. Maja Popović.

---

## The question

Given a question in Hindi, is it better to **keep everything in Hindi** — retrieve from a Hindi
corpus, generate a Hindi answer — or to **route through English**: translate the question, retrieve
and generate in English, then translate the answer back?

Hindi has ~600 million speakers but far less retrieval-ready text than English, and multilingual
embedding models represent it worse. So the translate-then-retrieve route buys you a richer
knowledge space and stronger English models, at the cost of two translation steps where meaning can
leak. Nobody has measured that trade-off for Hindi RAG under controlled conditions.

| | Research question | Metric |
|---|---|---|
| **RQ1** | Which pipeline retrieves better? | Recall@5, MRR |
| **RQ2** | Does translation quality predict answer quality? | chrF of the translated query vs. answer F1 |
| **RQ3** | Which produces better Hindi answers? | EM, token-F1, BERTScore + human ratings |
| **RQ4** | How do they handle Hindi morphology and named entities? | Error analysis + human fluency |

---

## Design

```
Pipeline 1 — Native Hindi RAG
  q_hi ──► BM25 + multilingual-e5 hybrid over Hindi corpus ──► Llama-3.3-70B ──► a_hi

Pipeline 2 — Translate-then-Retrieve
  q_hi ──► OPUS-MT hi→en ──► same hybrid over English corpus ──► Llama-3.3-70B ──► OPUS-MT en→hi ──► a_hi
```

Everything except the language path is held constant: same questions (seed 42), same retrieval
depth (K=5), same generator, same fusion weights, same scoring functions, temperature 0.

**The corpus trick that makes this work.** XQuAD is a professional translation of the same 240
passages into eleven languages, so the Hindi and English corpora are content-parallel. Both
retrievers therefore share **one passage id space**, and Recall@5 means the same event in both —
*did it find the passage containing the answer?* Language of retrieval is isolated as the only
variable.

**How RQ2 is measured.** The same parallel structure gives a free human reference for translation
quality: the English XQuAD question *is* a professional translation of the Hindi one. Scoring the
MT output against it with chrF gives a genuine, reference-based translation score at the point where
translation error first enters the pipeline. Correlating that with per-question answer F1 tests the
error-propagation hypothesis — and because the chrF reference is independent of the answer gold
standard, the correlation is not circular.

The exposé pre-registered a directional hypothesis (Spearman ρ > 0.30). The code tests it and
reports `SUPPORTED` / `NOT SUPPORTED`. **A null result is a finding**, not a failure.

---

## Layout

```
src/hindi_rag/     importable package — one module per pipeline stage
notebooks/         Colab notebook: the whole experiment, top to bottom
tests/             21 regression tests, no API key or GPU needed
scripts/           CLI runner for the full evaluation
docs/              pre-submission review of the thesis draft + required edits
thesis/            current thesis draft and the May 2026 exposé
results/           experiment outputs (gitignored)
```

---

## Running it

**In Colab (the intended path).** Open `notebooks/Hindi_RAG_Thesis_Pipeline.ipynb`, set a GPU
runtime, add your Groq key to Colab Secrets as `GROQ_API_KEY`, and run top to bottom. Start with
`SAMPLE_SIZE = 20` to smoke-test, then 100 for the reported run. Every evaluation checkpoints
after each question, so a disconnect costs one question — re-run the cell to resume.

**Locally.**

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...            # never hardcode it
python scripts/run_evaluation.py --sample-size 100
```

**Tests.**

```bash
pytest -q          # 21 tests, ~3s, downloads XQuAD once
```

The suite mocks the embedder and the LLM/MT calls, so it needs no key and no GPU. Every test pins
a bug that was live in the first implementation.

---

## What changed from the first implementation

The original notebook ran, printed numbers, and measured nothing. Three bugs:

**1. Retrieval never passed any text to the generator.** `hybrid_retrieve()` returned
`(title, score)` tuples; every call site did `results[0][0]`. The LLM's entire context was the
string `"Article_37"`. No answer was ever grounded in retrieved evidence.
→ `tests/test_pipeline.py::test_retrieval_returns_passage_text_not_titles`

**2. The two pipelines were the same system.** Both `translate_hi_to_en` and `translate_en_to_hi`
were `return text`, so "translate-then-retrieve" performed no translation.
→ `test_the_two_pipelines_are_not_the_same_system`

**3. Hybrid fusion was ~100% BM25.** Raw BM25 scores (unbounded, 0–30+) were summed with cosine
similarity (0–1), so the 0.4/0.6 weighting had almost no effect. Now each score family is min-max
normalised first.
→ `test_hybrid_fusion_normalises_before_weighting`

And four more:

- **The corpus was 10 Hindi sentences repeated 500 times.** Now real Wikipedia passages plus every
  gold evaluation context — which is also what makes Recall@5 and MRR *definable*, since the old
  corpus had no relevance labels at all.
- **chrF compared the answer to the question.** Now it scores the translation against a
  professional reference.
- **`token_f1` divided by zero** on an empty prediction, killing long runs.
- **Whitespace tokenisation glued the danda (।) onto the last token** of every Hindi sentence.

---

## For reviewers

Feedback very welcome — open an issue or comment on a line.

The places where a second opinion is worth most:

1. **`retrieval.py` — hybrid fusion.** Min-max normalisation per query is defensible but arbitrary.
   Reciprocal Rank Fusion would be the standard alternative. Does the choice change the ranking
   materially?
2. **`corpus.py` — is the corpus fair?** Both corpora contain all gold passages plus Wikipedia
   distractors. Is there a systematic advantage to either language in how distractors are sampled?
3. **`evaluation.py` — RQ2.** chrF of the translated *query* against the XQuAD English question is
   the independent variable. Is that the right place to measure translation error? The alternative
   is scoring the retrieved context or the back-translated answer.
4. **`generation.py` — the prompt.** It demands the shortest exact span, because EM against XQuAD's
   short gold answers is meaningless otherwise. Is that too aggressive? Does it disadvantage the
   Hindi side, where the model may be less good at following format instructions?
5. **`metrics.py` — normalisation.** Is stripping Devanagari punctuation and applying NFC enough
   for fair Hindi EM/F1, or does the morphology need more (for example matching on stems)?

What is **not** useful to review: the thesis chapter structure and reference list. Those are
tracked separately in `docs/` and are being handled with the supervisor.

---

## Status

The pipeline code is complete and tested. **The experiment has not been run yet** — no results
exist in this repo. `docs/thesis-evaluation-report.md` is an honest pre-submission review of the
current draft, and `docs/thesis-edits.md` lists the thesis changes the new implementation requires.

## Data

- **XQuAD** (Artetxe et al., 2020) — CC BY-SA 4.0, auto-downloaded.
- **MLQA** (Lewis et al., 2020) — CC BY-SA 3.0, auto-downloaded.
- **Wikipedia** — CC BY-SA, streamed from HuggingFace.

All public research benchmarks, no personal data.

## Licence

Code: MIT. The thesis text under `thesis/` is academic work and is not licensed for reuse.
