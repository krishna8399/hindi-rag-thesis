#!/usr/bin/env python3
"""Run the full comparison outside Colab.

    export GROQ_API_KEY=...
    python scripts/run_evaluation.py --sample-size 100
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hindi_rag import (Retriever, align_parallel_passages, build_corpus,  # noqa: E402
                       correlation_report, evaluate, export_human_eval,
                       load_squad_style, load_wikipedia, make_groq_generator,
                       make_opus_translator, native_pipeline, summarise,
                       translate_pipeline)
from hindi_rag.config import (CORPUS_SIZE, EMBED_MODEL, GROQ_MODEL,  # noqa: E402
                              RQ2_RHO_THRESHOLD, SEED, TOP_K)

XQUAD_URL = "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.%s.json"


def fetch_xquad(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for lang in ("hi", "en"):
        p = data_dir / f"xquad.{lang}.json"
        if not p.exists():
            print(f"downloading xquad.{lang}.json ...")
            urllib.request.urlretrieve(XQUAD_URL % lang, p)
        paths[lang] = p
    return paths


def make_corpus(lang, gold_passages, size, seed):
    try:
        distractors = load_wikipedia(lang)
        source = f"Wikipedia ({lang}) dump 20231101"
    except Exception as exc:                                  # noqa: BLE001
        distractors, source = [], "gold passages only"
        print(f"  ! Wikipedia unavailable ({type(exc).__name__}): {exc}")
        print(f"  ! falling back to {source} — say so in thesis section 5.2.4")
    corpus = build_corpus(gold_passages, distractors, target_size=size, seed=seed)
    print(f"  {lang}: {len(corpus)} passages | source: {source}")
    return corpus, source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample-size", type=int, default=100)
    ap.add_argument("--corpus-size", type=int, default=CORPUS_SIZE)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set. export it, never hardcode it.")
    args.out.mkdir(parents=True, exist_ok=True)

    from groq import Groq
    from sacrebleu.metrics import CHRF
    from sentence_transformers import SentenceTransformer

    chrf = CHRF()

    print("\n== data ==")
    paths = fetch_xquad(args.data_dir)
    hi_df, hi_passages = load_squad_style(paths["hi"], "xquad_hi")
    en_df, en_passages = load_squad_style(paths["en"], "xquad_en")
    hi_df["question_en_gold"] = en_df["question"].values
    en_df, en_passages = align_parallel_passages(hi_df, en_df, en_passages)
    print(f"  XQuAD-Hindi: {len(hi_df)} QA pairs over {len(hi_passages)} passages")

    print("\n== corpora ==")
    corpus_hi, source_hi = make_corpus("hi", hi_passages, args.corpus_size, args.seed)
    corpus_en, source_en = make_corpus("en", en_passages, args.corpus_size, args.seed)

    print("\n== models ==")
    embedder = SentenceTransformer(EMBED_MODEL)
    retriever_hi = Retriever(corpus_hi, embedder)
    retriever_en = Retriever(corpus_en, embedder)
    generate = make_groq_generator(Groq(api_key=os.environ["GROQ_API_KEY"]),
                                   model=GROQ_MODEL)
    hi2en = make_opus_translator("hi-en")
    en2hi = make_opus_translator("en-hi")

    print(f"\n== evaluating {args.sample_size} questions per pipeline ==")
    sample = hi_df.sample(args.sample_size, random_state=args.seed).copy()
    resume = not args.no_resume

    res_native = evaluate(
        lambda q: native_pipeline(q, retriever_hi, generate, args.top_k),
        sample, "native", chrf=chrf, progress=tqdm, resume=resume,
        out_csv=str(args.out / "native_raw.csv"))
    res_translate = evaluate(
        lambda q: translate_pipeline(q, retriever_en, generate, hi2en, en2hi, args.top_k),
        sample, "translate", chrf=chrf, progress=tqdm, resume=resume,
        out_csv=str(args.out / "translate_raw.csv"))

    summary = pd.DataFrame([summarise(res_native, "Native Hindi RAG"),
                            summarise(res_translate, "Translate-then-Retrieve")])
    summary.to_csv(args.out / "summary.csv", index=False)
    print("\n" + summary.to_string(index=False))

    print(f"\n== RQ2 (pre-registered: Spearman rho > {RQ2_RHO_THRESHOLD}) ==")
    rq2 = correlation_report(res_translate, "chrf_query", "f1")
    print(json.dumps(rq2, indent=2))
    pd.DataFrame([rq2]).to_csv(args.out / "rq2_correlation.csv", index=False)

    export_human_eval(res_native, res_translate, n=min(50, len(res_native)),
                      seed=args.seed,
                      sheet_csv=str(args.out / "human_eval_sheet.csv"),
                      key_csv=str(args.out / "human_eval_key.csv"))

    (args.out / "run_config.json").write_text(json.dumps({
        "sample_size": args.sample_size, "corpus_size": args.corpus_size,
        "top_k": args.top_k, "seed": args.seed, "groq_model": GROQ_MODEL,
        "embed_model": EMBED_MODEL, "corpus_source_hi": source_hi,
        "corpus_source_en": source_en}, indent=2))

    print(f"\ndone — outputs in {args.out}/")
    print("next: fill in the human evaluation sheet, then score it (see README)")


if __name__ == "__main__":
    main()
