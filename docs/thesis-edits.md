# Thesis edits implied by the new pipeline

Every choice in the notebook was made to keep your thesis text as close to correct as possible.
Nine edits, roughly two hours. Nothing here requires rewriting a chapter.

---

## 0. Before anything

**Revoke the Groq key `gsk_Bbhcfk...bcGDQ`** at console.groq.com. It was hardcoded in cell 26 of
the old notebook and is now in a shared file. Issue a new one and put it in Colab Secrets.

---

## 1. §5.2.4 Hindi Wikipedia Retrieval Corpus — REWRITE (required)

**Ctrl+F:** `repetition of 10 contextually diverse Hindi sentences 500 times`

This is the paragraph that would sink the thesis. The notebook prints the real corpus source and
size when it runs; write what it printed. Something like:

> The retrieval corpus comprises 5,000 Hindi passages. All 240 XQuAD-Hindi evaluation contexts are
> included so that each evaluation question has exactly one known-relevant passage, which is what
> makes Recall@5 and Mean Reciprocal Rank well defined. The remainder are passages drawn from the
> Hindi Wikipedia dump of 1 November 2023, segmented into chunks of approximately 700 characters
> at word boundaries with 100 characters of overlap. An equivalent English corpus of the same size
> was constructed from the parallel English XQuAD contexts and English Wikipedia, so that the two
> pipelines search corpora of comparable size and composition in their respective languages.

Tables 2 and 4 and §5.8.1 already say Wikimedia dumps, so they become true — no edit needed there.

---

## 2. §5.4.2 Translation Stage — REWRITE (required)

**Ctrl+F:** `acts as a configurable stub`

§5.4.2 already names OPUS-MT as one of two candidates, so just commit to it:

> Translation in both directions is performed by the Helsinki-NLP OPUS-MT models
> (`opus-mt-hi-en` and `opus-mt-en-hi`), open-source Marian NMT systems run locally on the GPU
> runtime. Decoding uses beam search with a beam width of 4, making the translation stage
> deterministic and therefore reproducible. A dedicated machine translation system was preferred
> over LLM-based translation so that the translation and generation stages remain functionally
> distinct, which is a precondition for attributing downstream error to the translation step.

Delete the sentence about the stub and the second backend.

---

## 3. §5.4.3 / §5.1 retrieval depth — ONE NUMBER

**Ctrl+F:** `hybrid_retrieve(query_en, top_k=3)` → change `3` to `5`.

That restores the K=5 control claimed in §5.1. While you're in §5.1, **Ctrl+F** `six design choices`
and either change it to `five` or add generation parameters as the sixth.

---

## 4. Table 5, Pipeline 2 retrieval corpus — CLARIFY

**Ctrl+F:** `English Wikipedia / translated`

Change to `English XQuAD contexts + English Wikipedia (~5,000 passages)` and add a sentence to
§5.4.3 explaining why:

> Because XQuAD is a professional translation of the same source passages into eleven languages,
> the English corpus contains the exact parallel counterparts of the Hindi evaluation passages.
> Both corpora therefore share a single passage identifier space, and Recall@5 and MRR measure the
> same event in both pipelines — whether the passage containing the answer was retrieved. This
> isolates language of retrieval as the independent variable, holding content constant.

That last sentence is a genuine methodological strength. Say it out loud in §4.5 too.

---

## 5. §5.5.4 and RQ2 — the important one

**Ctrl+F:** `chrf.corpus_score`

Currently chrF compares the final Hindi answer to the Hindi gold answer, which is not translation
quality and is near-circular against EM/F1. The notebook now scores the machine-translated question
against XQuAD's professional English question — a real reference-based MT score. Replace the
measurement description with:

> Translation quality is measured with chrF (Popović, 2015) computed between the machine-translated
> English query and the corresponding professionally translated English question supplied by the
> XQuAD corpus, which serves as a human reference translation. This yields a per-question,
> reference-based measure of translation fidelity at the point in the pipeline where translation
> error first enters. Per-question chrF is then correlated with per-question answer F1 using
> Pearson and Spearman coefficients, testing the pre-registered hypothesis that
> ρ > 0.30.

**And add Popović (2015) to the reference list** — you are now citing it, and it is your
supervisor's paper. Copy the entry from your exposé.

Reinstating the pre-registered ρ > 0.30 threshold from your exposé also strengthens §6.5.2: you
stated a directional hypothesis in advance and tested it. The notebook prints SUPPORTED or
NOT SUPPORTED. **Either result is a finding** — a null result here is publishable and entirely
defensible, so don't be tempted to reframe it if it comes out negative.

---

## 6. Table 6, temperature — ONE CELL

**Ctrl+F:** `Balanced accuracy and response diversity`

Change `0.7` to `0.0` and the justification to `Deterministic output for reproducible evaluation`.
Extractive QA has one correct span, and §5.7 claims reproducibility — temperature 0.7 contradicts
that claim. If you prefer to keep 0.7, you must instead state that results vary between runs.

---

## 7. §5.6 Human evaluation — MATCH REALITY

**Ctrl+F:** `Three evaluators who possess B2 level`

The notebook exports a genuinely blinded sheet (pipeline column stripped, rows shuffled, key held
separately). Describe whatever you actually do. If you annotate alone, your exposé's design is the
honest version:

> Human evaluation was performed by the author, a native Hindi speaker, on a stratified sample of
> 50 questions per pipeline. Annotation was conducted blind: pipeline outputs were pooled,
> shuffled and stripped of system identifiers before rating, with the mapping withheld until
> scoring was complete. [If you get a second annotator:] A second Hindi-speaking annotator rated a
> 20-item overlap, and inter-annotator agreement is reported as quadratic-weighted Cohen's κ.

If you end up with one annotator, say so in §6.6.5 and list it in Limitations. That is a
limitation, not a flaw.

---

## 8. §5.3.2 BM25 tokenisation — ONE SENTENCE

The tokeniser now strips the danda (।) and double danda (॥) rather than gluing them onto the final
token, which was corrupting the last token of every Hindi sentence. Add:

> Tokenisation splits on whitespace and Devanagari sentence punctuation. It remains surface-form
> based and performs no morphological normalisation, which is the vocabulary-mismatch limitation
> discussed in §3.4.1.

That turns a bug into a stated, argued design choice — which it genuinely is.

---

## 9. §5.2.2 MLQA — DECIDE

If the MLQA download works in Colab, its passages join the corpus and you can run a second
evaluation on it. If it does not, **Ctrl+F** `MLQA-Hindi: Extended Evaluation Dataset` and cut it
to one sentence in future work, then remove the external-validity claim in §4.5 that depends on
multiple benchmarks (**Ctrl+F** `Multiple Hindi QA benchmark usage`).

---

## Then

Replace all 79 `[INSERT ...]` placeholders from the table the notebook prints, insert
`fig_metrics.png` and `fig_rq2_scatter.png`, add a List of Figures, and rewrite Chapters 6 and 7 in
the past tense reporting what happened. The `error_analysis_cases.csv` gives you the eight biggest
disagreements between the pipelines for §6.9 and RQ4.

Everything else in the tracker (structure, front matter, references) is unchanged by this work.
