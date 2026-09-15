"""Regression tests for the Hindi RAG pipeline.

Every test here pins a bug that was live in the original notebook. They run on
real XQuAD data with the two external services (dense embeddings, LLM/MT calls)
replaced by deterministic mocks, so the suite needs no API key and no GPU.

    pytest -q
"""
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from hindi_rag import (Retriever, align_parallel_passages, build_context,
                       build_corpus, chunk_text, correlation_report, evaluate,
                       exact_match, export_human_eval, hindi_tokenize, minmax,
                       native_pipeline, normalize_answer, recall_at_k,
                       reciprocal_rank, score_human_eval, summarise, token_f1,
                       translate_pipeline)

DATA = Path(__file__).parent / "data"
XQUAD_URL = "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.%s.json"


# ───────────────────────────────────────────────────────────────── fixtures
@pytest.fixture(scope="session")
def xquad():
    """Download XQuAD hi/en once, parse both, and align them."""
    from hindi_rag import load_squad_style

    DATA.mkdir(exist_ok=True)
    paths = {}
    for lang in ("hi", "en"):
        p = DATA / f"xquad.{lang}.json"
        if not p.exists():
            try:
                urllib.request.urlretrieve(XQUAD_URL % lang, p)
            except Exception as exc:                        # noqa: BLE001
                pytest.skip(f"XQuAD unavailable: {exc}")
        paths[lang] = p

    hi_df, hi_passages = load_squad_style(paths["hi"], "xquad_hi")
    en_df, en_passages = load_squad_style(paths["en"], "xquad_en")
    hi_df["question_en_gold"] = en_df["question"].values
    en_df, en_passages = align_parallel_passages(hi_df, en_df, en_passages)
    return hi_df, hi_passages, en_df, en_passages


class MockEmbedder:
    """Deterministic hashed bag-of-words; stands in for multilingual-e5."""

    D = 256

    def encode(self, texts, batch_size=32, show_progress_bar=False,
               normalize_embeddings=True, convert_to_numpy=True):
        out = np.zeros((len(texts), self.D))
        for i, t in enumerate(texts):
            for tok in hindi_tokenize(re.sub(r"^(query|passage):\s*", "", t)):
                out[i, hash(tok) % self.D] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


@pytest.fixture(scope="session")
def retrievers(xquad):
    hi_df, hi_passages, en_df, en_passages = xquad
    emb = MockEmbedder()
    distractors = [
        {"id": f"wiki_{i}", "text": t, "title": ""}
        for i, t in enumerate(chunk_text(" ".join(hi_df["context"].head(80))))
    ]
    corpus_hi = build_corpus(hi_passages, distractors, target_size=400)
    corpus_en = build_corpus(en_passages, [], target_size=len(en_passages))
    return (Retriever(corpus_hi, emb, verbose=False),
            Retriever(corpus_en, emb, verbose=False), corpus_hi)


# ──────────────────────────────────────────────────────────────────── data
def test_contexts_are_not_truncated(xquad):
    """The original notebook cut every context at 500 chars + '...'."""
    hi_df = xquad[0]
    assert not hi_df["context"].str.endswith("...").any()
    assert hi_df["context"].str.len().max() > 1500


def test_xquad_is_parallel_and_id_aligned(xquad):
    """RQ2's reference translation and the shared id space both depend on this."""
    hi_df, hi_passages, en_df, en_passages = xquad
    assert len(hi_df) == len(en_df) == 1190
    assert list(hi_df["id"]) == list(en_df["id"])
    assert list(hi_df["gold_passage_id"]) == list(en_df["gold_passage_id"])
    assert {p["id"] for p in hi_passages} == {p["id"] for p in en_passages}


def test_align_rejects_unaligned_input(xquad):
    hi_df, _, en_df, en_passages = xquad
    with pytest.raises(ValueError):
        align_parallel_passages(hi_df, en_df.iloc[::-1], en_passages)


# ────────────────────────────────────────────────────────────────── corpus
def test_corpus_keeps_every_gold_passage_and_deduplicates(xquad):
    """Recall@5 is undefined unless every question's gold passage is present."""
    _, hi_passages, _, _ = xquad
    distractors = [{"id": f"d{i}", "text": f"distractor {i}", "title": ""}
                   for i in range(1000)]
    corpus = build_corpus(hi_passages, distractors, target_size=600)
    ids = [d["id"] for d in corpus]
    assert len(ids) == len(set(ids)), "duplicate passage ids"
    assert {p["id"] for p in hi_passages} <= set(ids)


def test_corpus_has_real_variety(xquad):
    """The original corpus was 10 unique sentences repeated 500 times."""
    _, hi_passages, _, _ = xquad
    corpus = build_corpus(hi_passages, [], target_size=len(hi_passages))
    assert len({d["text"] for d in corpus}) > 200


def test_chunker_respects_target_size():
    chunks = chunk_text(" ".join(f"वाक्य {i} है।" for i in range(400)),
                        target=700, overlap=100)
    assert len(chunks) > 3
    assert max(len(c) for c in chunks) <= 800


# ──────────────────────────────────────────────────────────── tokenisation
def test_danda_is_stripped_not_glued_to_the_last_token():
    assert hindi_tokenize("भारत की राजधानी क्या है।") == \
        ["भारत", "की", "राजधानी", "क्या", "है"]


def test_normalisation_handles_devanagari_punctuation():
    assert normalize_answer("फ्रेस्नो स्ट्रीट, और थॉर्न एवेन्यू।") == \
        "फ्रेस्नो स्ट्रीट और थॉर्न एवेन्यू"
    assert exact_match("फ्रेस्नो स्ट्रीट, और थॉर्न एवेन्यू।",
                       "फ्रेस्नो स्ट्रीट और थॉर्न एवेन्यू") == 1.0


def test_token_f1_survives_an_empty_prediction():
    """This raised ZeroDivisionError and killed long evaluation runs."""
    assert token_f1("", "308") == 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("308 अंक", "308") == pytest.approx(2 / 3)


# ─────────────────────────────────────────────────────────────── retrieval
def test_hybrid_fusion_normalises_before_weighting():
    """Raw BM25 (0-30+) summed with cosine (0-1) is ~100% BM25 whatever the
    weights say. Min-max normalising first makes the 0.4/0.6 split real."""
    bm25 = np.array([30.0, 12.0, 1.0, 0.0])
    dense = np.array([0.31, 0.95, 0.40, 0.10])
    raw = 0.4 * bm25 + 0.6 * dense
    fused = 0.4 * minmax(bm25) + 0.6 * minmax(dense)
    assert int(np.argmax(raw)) == 0
    assert int(np.argmax(fused)) == 1


def test_minmax_handles_a_constant_array():
    assert np.allclose(minmax(np.array([5.0, 5.0, 5.0])), 0.0)


def test_retrieval_returns_passage_text_not_titles(xquad, retrievers):
    """The original hybrid_retrieve returned (title, score), and every caller
    did results[0][0] -- so the LLM's whole context was 'Article_37'."""
    hi_df = xquad[0]
    retriever_hi = retrievers[0]
    hits = retriever_hi.retrieve(hi_df.iloc[0]["question"], top_k=5)
    assert len(hits) == 5
    assert all(len(h["text"]) > 40 for h in hits)
    assert not any(re.fullmatch(r"Article_\d+", h["text"]) for h in hits)
    assert all({"rank", "score", "id", "text"} <= set(h) for h in hits)


def test_build_context_assembles_real_evidence(xquad, retrievers):
    hi_df = xquad[0]
    hits = retrievers[0].retrieve(hi_df.iloc[0]["question"], top_k=5)
    ctx = build_context(hits)
    assert len(ctx) > 1000
    assert hits[0]["text"][:60] in ctx


def test_recall_and_mrr_are_computable_and_not_degenerate(xquad, retrievers):
    hi_df = xquad[0]
    retriever_hi = retrievers[0]
    sample = hi_df.sample(40, random_state=42)
    hits = [retriever_hi.retrieve(r["question"], 5) for _, r in sample.iterrows()]
    rec = np.mean([recall_at_k(h, r["gold_passage_id"])
                   for h, (_, r) in zip(hits, sample.iterrows())])
    mrr = np.mean([reciprocal_rank(h, r["gold_passage_id"])
                   for h, (_, r) in zip(hits, sample.iterrows())])
    assert 0.0 < rec <= 1.0
    assert 0.0 < mrr <= rec + 1e-9


def test_reciprocal_rank_is_zero_when_gold_is_absent():
    hits = [{"rank": 1, "id": "x"}, {"rank": 2, "id": "y"}]
    assert reciprocal_rank(hits, "missing") == 0.0
    assert recall_at_k(hits, "missing") == 0.0
    assert reciprocal_rank(hits, "y") == 0.5


# ──────────────────────────────────────────────────────────────── pipelines
@pytest.fixture
def mocked_pipelines(xquad, retrievers):
    hi_df, _, en_df, _ = xquad
    retriever_hi, retriever_en, _ = retrievers
    gold = dict(zip(hi_df["id"], hi_df["answer"]))
    q2id = dict(zip(hi_df["question"], hi_df["id"]))
    en2id = dict(zip(en_df["question"], en_df["id"]))
    mt = dict(zip(hi_df["question"], hi_df["question_en_gold"]))

    def generate(question, context, lang="hi"):
        qid = q2id.get(question) or en2id.get(question)
        if qid and abs(hash(qid)) % 3:
            return gold[qid]
        return " ".join(context.split()[:3])

    def hi2en(text):
        out = mt.get(text, text)
        return " ".join(out.split()[:-2]) if abs(hash(text)) % 3 == 0 else out

    return (lambda q: native_pipeline(q, retriever_hi, generate),
            lambda q: translate_pipeline(q, retriever_en, generate, hi2en, lambda t: t))


def test_the_two_pipelines_are_not_the_same_system(xquad, mocked_pipelines):
    """Both translation functions used to be `return text`, which made the
    translate pipeline byte-identical to the native one."""
    hi_df = xquad[0]
    run_native, run_translate = mocked_pipelines
    q = hi_df.iloc[0]["question"]
    a, b = run_native(q), run_translate(q)
    assert b["question_en"] != b["question_hi"], "translation must change the query"
    assert a["context"] != b["context"], "pipelines must search different corpora"


def test_evaluation_scores_every_stage(xquad, mocked_pipelines, tmp_path):
    hi_df = xquad[0]
    run_native, run_translate = mocked_pipelines
    sample = hi_df.sample(15, random_state=42)
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    nat = evaluate(run_native, sample, "native", chrf=chrf,
                   out_csv=str(tmp_path / "n.csv"), resume=False)
    tra = evaluate(run_translate, sample, "translate", chrf=chrf,
                   out_csv=str(tmp_path / "t.csv"), resume=False)
    assert len(nat) == len(tra) == 15
    assert {"em", "f1", "recall@5", "rr"} <= set(nat.columns)
    assert tra["chrf_query"].notna().all(), "RQ2 needs a translation score per question"
    assert tra["recall@5"].mean() > 0, "shared id space should let pipeline 2 score"
    assert summarise(nat, "native")["n"] == 15


def test_evaluation_resumes_from_its_checkpoint(xquad, mocked_pipelines, tmp_path):
    hi_df = xquad[0]
    run_native, _ = mocked_pipelines
    sample = hi_df.sample(10, random_state=1)
    out = str(tmp_path / "c.csv")
    first = evaluate(run_native, sample, "native", out_csv=out, resume=False)
    again = evaluate(run_native, sample, "native", out_csv=out, resume=True)
    assert len(again) == len(first) == 10


# ───────────────────────────────────────────────────────────────────── RQ2
def test_correlation_reports_rather_than_returning_nan():
    import pandas as pd

    flat = pd.DataFrame({"chrf_query": [50.0, 60.0, 70.0], "f1": [0.5, 0.5, 0.5]})
    assert "note" in correlation_report(flat)

    rng = np.random.default_rng(0)
    x = rng.uniform(40, 100, 60)
    varied = pd.DataFrame({"chrf_query": x, "f1": x / 100 + rng.normal(0, .05, 60)})
    rep = correlation_report(varied)
    assert rep["spearman_rho"] > 0.3 and rep["hypothesis_rho_gt_0.3"] is True


# ─────────────────────────────────────────────────────────── human eval
def test_human_eval_sheet_is_actually_blinded(xquad, mocked_pipelines, tmp_path):
    hi_df = xquad[0]
    run_native, run_translate = mocked_pipelines
    sample = hi_df.sample(12, random_state=3)
    nat = evaluate(run_native, sample, "native", resume=False)
    tra = evaluate(run_translate, sample, "translate", resume=False)

    sheet, key = export_human_eval(
        nat, tra, n=12, sheet_csv=str(tmp_path / "s.csv"),
        key_csv=str(tmp_path / "k.csv"))

    assert "pipeline" not in sheet.columns and "_pipeline" not in sheet.columns
    assert set(sheet["item_id"]) == set(key["item_id"])
    order = [key.set_index("item_id").loc[i, "pipeline"] for i in sheet["item_id"]]
    assert len(set(order[:8])) == 2, "rows must be interleaved, not grouped"
    assert set(key["pipeline"]) == {"native", "translate"}


def test_agreement_scoring_produces_means_cis_and_kappa(xquad, mocked_pipelines, tmp_path):
    hi_df = xquad[0]
    run_native, run_translate = mocked_pipelines
    sample = hi_df.sample(10, random_state=4)
    nat = evaluate(run_native, sample, "native", resume=False)
    tra = evaluate(run_translate, sample, "translate", resume=False)
    sheet, _ = export_human_eval(nat, tra, n=10, sheet_csv=str(tmp_path / "s.csv"),
                                 key_csv=str(tmp_path / "k.csv"))

    rng = random.Random(7)
    filled = {}
    for who in ("a1", "a2"):
        f = sheet.copy()
        for col in ("faithfulness_1_5", "fluency_1_5", "relevance_1_5"):
            f[col] = [rng.randint(2, 5) for _ in range(len(f))]
        path = tmp_path / f"{who}.csv"
        f.to_csv(path, index=False)
        filled[who] = str(path)

    summary, kappas = score_human_eval(filled, str(tmp_path / "k.csv"))
    assert set(summary["pipeline"]) == {"native", "translate"}
    assert "faithfulness_1_5_ci95" in summary.columns
    assert len(kappas) == 3
