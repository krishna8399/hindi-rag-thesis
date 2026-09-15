# Pre-submission evaluation — *Evaluating Retrieval-Augmented Generation for Hindi Question Answering*

**Author:** Krishna Singh · M.Sc. Artificial Intelligence, IU International University of Applied Sciences
**Supervisor:** Prof. Dr. Maja Popović
**Documents compared:** `Thesis_Expose_revised.pdf` (May 2026) · supervisor feedback rounds 1 and 2 · `Thesis version 3.docx`
**Review date:** 15 September 2026

---

## 1. Verdict

**Do not submit this draft.** The reason is not formatting or style — it is that the experiment at the centre of the thesis has not been run, and the document says so in several places in its own words.

Three findings establish that:

1. **Chapter 6 contains no results.** 79 `[INSERT ...]` placeholders across four uncaptioned tables. Every finding is written conditionally: *"In case the native pipeline produces the highest value, it means…"*. Chapter 7 then discusses those non-results, so RQ1–RQ4 are formally unanswered.
2. **The retrieval corpus is not Hindi Wikipedia.** Section 5.2.4 states the corpus was built *"through the repetition of 10 contextually diverse Hindi sentences 500 times each to obtain 5,000 documents."* Retrieval over ten unique sentences cannot produce a meaningful Recall@5 or MRR. Tables 2 and 4 and the ethics section (5.8.1) simultaneously claim the corpus comes from Wikimedia dumps, so the thesis misdescribes its own data in three places.
3. **The translation stage is a stub.** Section 5.4.2 states that `translate_hi_to_en()` *"acts as a configurable stub, and in production it can use either of two translation backends."* If T() is a stub, the translate-then-retrieve pipeline does not exist as an implemented system, and RQ2 has no data source at all.

There is a fourth issue that is separate from all of this and more urgent than any of it.

### The integrity problem — deal with this first

Chapters 6 and 7 still carry machine-generated provenance markers: **21 hidden `filecite…turnNfileN` markers** and **7 `citeturn0searchN` web-search markers**, embedded in the Word file as non-printing characters at the ends of sentences. Alongside them sit these sentences, in the body text:

> *"The provided **UC-17218_updated.docx** file contains the experimental design and assessment scheme… but it lacks a filled-in table of the results."* (§6.1)

> *"As the **supplied thesis file** includes the experimental setup and evaluation methodology but not the results, this chapter intentionally does not manufacture any empirical results."* (§6.12)

> *"The **uploaded paper** includes Recall@5 and Mean Reciprocal Rank (MRR) as the metrics for retrieval…"* (§6.1)

These are a tool writing *about* your thesis as an external document it was handed — including a filename you never otherwise mention. Read together with the AI Usage Declaration's own sentence, *"The code and text were all generated using AI,"* an examiner has a straightforward case that the text was not written by you. IU treats that as an examination matter, not a formatting slip.

Strip every one of these today, whatever else you decide about the timeline. They are searchable: look for `filecite` in Word's find box, and check the ends of sentences in §6.1–6.12 and §7.1–7.5 for invisible characters. Then rewrite §6.1 and §6.12 as ordinary academic prose — or delete them entirely, since your supervisor asked twice for chapter introductions and summaries to be removed.

### What is actually in good shape

The literature coverage in Chapter 2 is genuinely competent and current. The experimental design — controlled comparison, one independent variable, shared generator, stage-separated metrics, triangulation of automatic and human evidence — is sound and well argued. The writing is clear. The Methodology/Experimental Setup split your supervisor asked for was done correctly. None of that is the problem. The problem is that a well-designed experiment was described rather than performed.

---

## 2. Where the thesis stands against Prof. Popović's feedback

Fourteen items of feedback across two rounds. **One is fully implemented.** Full detail is in the *Supervisor Compliance* tab of the tracker.

### Done

**Methodology and Experimental Setup are now two separate chapters**, split exactly along the line she drew — Chapter 4 covers design, comparative logic, variables, controls and procedure; Chapter 5 covers datasets, models, configurations, evaluation protocol, infrastructure and ethics. This was the substance of her round-2 objection and you resolved it.

### Not done — and she asked twice

**The overall chapter structure.** She specified: *1 Introduction / 2 Literature review (ending in research gap and objectives) / 3 Methodology / 4 Experimental setup / 5 Results / 6 Conclusions (6.1 summary and RQ answers, 6.2 limitations, 6.3 future directions).* The thesis has seven chapters with a **Chapter 3: Theoretical Background** inserted that she never asked for, pushing everything down by one. Chapter 2 does end with a research gap, which is good, but not with the objectives.

**Chapter 1's internal structure.** She specified four sections: *1.1 Background and motivation / 1.2 Problem formulation and research questions / 1.3 Thesis structure / 1.4 AI declaration.* The thesis has eight, including the separate **1.3 Research Objectives**, **1.4 Research Questions** and **1.5 Significance of the Study** she called "not needed", the **1.6 Scope and Limitations** she said belongs in experimental setup, and **Table 1**, which is precisely the detailed objectives table she said was unnecessary.

**Chapter introductions and summaries.** Your change log says these were removed throughout. They were not: **6.1 Introduction**, **6.12 Chapter Summary** and **7.1 Introduction** are all still there. And the "Conceptual Framework and Chapter Summary" subsection she asked you to delete from Chapter 2 now appears as **3.6 Theoretical Framework: Integrative Summary** — the same construct, relocated to the chapter she didn't want.

**Chapter 2's length.** The subsection depth is fixed — one level, seven subsections, good. But length is unchanged at ~4,000 words, and a second literature-like chapter of ~4,050 words was added covering much of the same material. Her note was that Chapter 2 was too long; the draft roughly doubles the literature volume.

### Partly done

**References.** Now one alphabetical APA list, correctly ordered throughout — that part is right. But it contains 2 duplicate entries, 6 entries never cited, 2 in-text citations with no entry, 1 entry whose author field reads "CrossRAG authors", 4 entries with wrong bibliographic details, and **4 key sources missing entirely**. See §4.

---

## 3. Where the thesis departs from your exposé

Full table in the *Expose vs Thesis* tab. Most departures are fine — a stretch goal dropped, better hardware, a stronger generator. Four are not, and one of those is the most consequential change in the whole document.

### The chrF redefinition (this is the one that matters)

Your exposé committed to a specific, defensible design:

> *"to measure translation quality of intermediate steps in the translate-and-retrieve pipeline using chrF, and to test the hypothesis that chrF score of **retrieved context** positively correlates with answer F1 (Spearman ρ > 0.3)."*

The thesis computes something different. Section 5.4.3 and 5.5.4 both show:

```
chrf.corpus_score([answer_hi], [[reference_hi]]).score
```

That is chrF between the **final Hindi answer** and the **Hindi gold answer** — an answer-similarity metric, not a translation-quality metric. It is then correlated against EM and F1, which are computed against *the same gold answer*. The correlation is close to circular by construction, and RQ2 as implemented cannot test the error-propagation hypothesis it was written to test.

Your exposé's version tests a real causal chain: translation degrades → retrieved context degrades → answer degrades. Go back to it. Score chrF on an actual translation output against a reference — the translated query, the translated context, or a round-trip back-translation — and correlate *that* with per-question answer F1. If only the current measurement is feasible in the time available, rename it honestly (*character-level answer overlap*) and restate RQ2 to match. Do not leave a metric labelled "translation quality" that measures no translation.

While you are there: reinstate the pre-registered **ρ > 0.3** threshold. Stating a directional hypothesis in advance and then testing it is a genuine methodological strength of your exposé, and the thesis currently discards it in favour of "a positive correlation will validate the hypothesis" — which is unfalsifiable as written.

### The other three

| | Exposé | Thesis |
|---|---|---|
| **Translation model** | TranslateGemma 4B, NLLB-200 as optional MT baseline | A stub; optionally OPUS-MT or Llama-3.3-70B. Neither TranslateGemma nor NLLB appears anywhere |
| **Retrieval corpus** | Filtered Hindi Wikipedia snapshot | 10 sentences × 500 = 5,000 synthetic documents (while Tables 2/4 and §5.8.1 still say Wikimedia dumps) |
| **AI declaration** | Brainstorming, code assistance, language polishing; all use logged | *"The code and text were all generated using AI"*; no log; refers to an appendix that doesn't exist |

On the last one: your exposé's wording is the accurate and defensible one. The thesis version is both self-incriminating and inconsistent with §5.8.2, which describes AI use only *"for code generation, debugging, and RAG pipeline answer generation."* Write one accurate declaration, make §5.8.2 agree with it, and add the AI-usage log appendix it promises. Precision here protects you; vagueness does not.

Departures that are fine but need one sentence each in Limitations: the third hybrid pipeline being descoped, COMET being dropped, MLQA-Hindi going unused, and the move from local hardware to Colab.

---

## 4. Citations and references

42 entries. Details in the *Citation Issues* tab; the headline items:

**chrF's own paper is missing.** Popović (2015) — the paper that introduced the metric at the centre of your RQ2, written by your supervisor — is cited nowhere and absent from the reference list. It is correctly formatted in your exposé. Copy it across and cite it in §3.5.3 and §5.5.4.

**Three more foundational sources are missing**, all present in your exposé: Lewis et al. (2020a) for RAG itself, Robertson & Zaragoza (2009) for BM25, Karpukhin et al. (2020) for DPR. The Lewis omission also leaves every `Lewis et al. (2020b)` citation with a dangling suffix and no 2020a to pair with.

**Four entries have wrong details, and your exposé has three of them right.** Artetxe's page range (4423–4437 should be 4623–4637); the MLQA entry names *Schwartz, H.* where the co-author is *Schwenk, H.*; Belz et al. contains the garbled fragment `(pp. 2reproducibility)`; and the Self-RAG entry lists ~13 authors where the paper has five. An examiner comparing the two documents sees bibliographic accuracy getting *worse* between proposal and thesis.

**`Goyal et al. (2022)` is ambiguous** — two different papers share the key, and the FLORES-200 entry carries arXiv:2207.04672, which is the NLLB paper (as your own exposé correctly records). Decide which benchmark you used and cite it consistently.

**One entry's author field is a placeholder:** `CrossRAG authors. (2026).` That cannot go to an examiner.

Also: 2 duplicates (Longpre MKQA, Thakur BEIR), 6 entries never cited, and the garbled in-text citation *"Et al. Es (2023) has come up with a new framework called RAGAS"* in §2.6.

---

## 5. Internal contradictions

These are the ones a careful examiner will find, and each undercuts a claim the thesis makes about its own rigour.

**Retrieval depth is not controlled.** §5.1 lists as control #3 that *"the retrieval depth remains the same for all retrieval layers: K=5."* §5.4.3 calls `hybrid_retrieve(query_en, top_k=3)`. If Pipeline 2 retrieves 3 and Pipeline 1 retrieves 5, depth is a second uncontrolled variable and Recall@5 is not defined for Pipeline 2 at all.

**Pipeline 2's corpus is undefined.** Table 5 says *"English Wikipedia / translated."* §5.4.3 says Pipeline 2 uses *"exactly the same `hybrid_retrieve` … as was used in Pipeline 1."* No English corpus is described anywhere in §5.2. If Pipeline 2 searches the Hindi corpus with an English query, it isn't translate-then-retrieve and the premise of the comparison collapses.

**§5.1 promises "six design choices" and lists five.**

**§5.4.4 says "Both models produce identical output `answer_hi` for each query."** You mean the same output *format*. As written, it says the two pipelines return identical answers — which would make the comparison vacuous.

**§1.7 describes eight chapters**, ending with *"Chapter 8 Conclusion and Future Work."* The thesis has seven.

**§3.3.1 contains two sentences duplicated back-to-back** with the space missing at the join (*"…on the target language.The setting of zero-shot…"* and *"…zero-shot performance most.Hindi is an inflectionally rich…"*), and opens with a sentence fragment that has no main verb.

---

## 6. Presentation

**Missing front matter.** No abstract. No declaration of authorship — at IU, a missing signed affidavit can get the submission refused outright. No list of figures, no list of abbreviations, no appendix. The title page fields are blank: `Student ID:` and `Date:` with nothing after them, no author name, no supervisor, no programme, no submission date.

**No figures at all.** Zero images in the document. §3.6 carries the placeholder *"[Figure 3.1: Conceptual diagram of native Hindi RAG and translate-then-retrieve pipeline architectures … to be inserted as a visual in the final submitted version]"*. At minimum you need the pipeline architecture diagram and, once results exist, a grouped bar chart of metrics by pipeline and a scatter of chrF against per-question F1 for RQ2.

**Table captions carry stale page numbers.** Six of eight captions have a hard-typed number after a tab — *"Table 4: Dataset Overview→30"* — so the List of Tables displays two numbers per row (*"Dataset Overview 30 40"*). Delete from the tab to end of line in each caption, then update the field. Four Chapter 6 tables have no captions at all; the document has 12 tables but only 8 are numbered.

**Formatting is largely fine.** Base style is Arial 11 as intended. A few Times New Roman runs (~300 characters) and some 10pt/16pt inline runs remain, plus leftover highlight formatting on the §3.4 heading.

**Length is on target — for now.** ~26,960 words of main text, roughly 82 pages, inside the 80 ± 10% requirement. But that includes 6,500 words of Chapter 6 scaffolding. Replacing it with real findings will shrink the chapter substantially, so don't cut elsewhere until you see what's left. Chapters 3 and 4 are where the slack is: Chapter 3 should merge into Chapter 2 per the supervisor's structure, and Chapter 4 runs ~4,150 words of which §4.2 restates the RQs, §4.3 restates Chapter 3, and §4.9 restates §4.5.

**Tense.** Chapters 4 and 5 are written in the future — *"Benchmark questions will be used"*, *"The three evaluators … will be chosen for the purpose"*. That is proposal voice, and it tells the examiner the work hadn't been done when the chapter was written. Convert to past tense, but do it after the results exist so the tense matches reality.

---

## 7. What to do, in order

**Today**

Strip every `filecite` and `citeturn` marker, and delete the three sentences that reference "the provided UC-17218_updated.docx", "the supplied thesis file" and "the uploaded paper". This is independent of everything else and carries the highest downside risk.

**This week**

Email Prof. Popović. Be direct: the pipelines are implemented but the full evaluation has not been run, the retrieval corpus needs rebuilding, and you need to agree a realistic timeline. Going to her now with an honest status and a plan is a far better position than submitting this draft or missing a deadline silently. Bring the *Supervisor Compliance* tab — showing you've tracked her feedback item by item will help.

**Then, in dependency order**

1. **Build the real Hindi Wikipedia corpus** (F02). Nothing downstream is valid without it. A few thousand articles, chunked into passages, with the dump date and filtering rule documented.
2. **Commit to a translation backend and run it** (F03). One model, named, both directions.
3. **Fix what chrF measures** (F05), then run the full evaluation on XQuAD-Hindi at n=50 or 100, seed 42, `top_k=5` for both pipelines (F16).
4. **Run the human evaluation** (F21). Your exposé's design — you annotate 50 items blinded, plus one second Hindi speaker on a 20-item overlap for Cohen's κ — is smaller than the three-annotator design in the thesis and still defensible. Take the smaller one.
5. **Rewrite Chapters 6 and 7 in past tense against the actual numbers**, deleting every conditional passage.
6. **Restructure to her six chapters** (F06, F07, F08): merge Chapter 3 into Chapter 2, rebuild Chapter 1 as four sections, delete every chapter introduction and summary, renumber.
7. **Front matter and figures** (F09, F23): abstract, declaration of authorship, title page, architecture diagram, results charts, appendix.
8. **References** (F10–F15): most of these are copy-paste from your own exposé.
9. **The small consistency fixes** (F16–F32): an afternoon, working down the Fix List with the Ctrl+F column.

---

*35 findings: 4 blockers, 6 critical, 13 major, 9 minor, 3 polish. Each one in the accompanying tracker carries an exact search string that lands you on it in the Word file.*
