"""Evaluation loop with checkpointing, plus the RQ2 correlation test.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import os

import pandas as pd

from .config import RQ2_RHO_THRESHOLD, TOP_K
from .metrics import exact_match, token_f1
from .retrieval import recall_at_k, reciprocal_rank


def evaluate(pipeline_fn, sample_df, name, gold_col="gold_passage_id",
             chrf=None, out_csv=None, resume=True, progress=None):
    """Run one pipeline over a sample and score every stage.

    Writes a per-question CSV after each item so a Colab disconnect costs one
    question, not the whole run. Re-running with resume=True skips finished ids.
    """
    done = {}
    if resume and out_csv and os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = {str(r["id"]): r.to_dict() for _, r in prev.iterrows()}
        print(f"  resuming {name}: {len(done)} already done")

    rows, iterator = [], sample_df.iterrows()
    if progress:
        iterator = progress(iterator, total=len(sample_df), desc=name)

    for _, item in iterator:
        qid = str(item["id"])
        if qid in done:
            rows.append(done[qid])
            continue

        out = pipeline_fn(item["question"])
        pred, gold = out.get("answer_hi", ""), item["answer"]
        row = {
            "id": qid, "pipeline": name, "question_hi": item["question"],
            "gold_answer": gold, "prediction": pred,
            "em": exact_match(pred, gold), "f1": token_f1(pred, gold),
            "recall@5": recall_at_k(out["retrieved"], item[gold_col]),
            "rr": reciprocal_rank(out["retrieved"], item[gold_col]),
            "retrieved_ids": "|".join(r["id"] for r in out["retrieved"]),
            "context": out["context"][:1500],
        }
        if "question_en" in out:
            row["question_en"] = out["question_en"]
            row["answer_en"] = out.get("answer_en", "")
            # RQ2: reference-based translation quality against XQuAD's
            # professional English question. This is a real MT score.
            if chrf is not None and item.get("question_en_gold"):
                row["chrf_query"] = chrf.sentence_score(
                    out["question_en"], [item["question_en_gold"]]).score
        if chrf is not None:
            row["chrf_answer"] = chrf.sentence_score(pred or "", [gold]).score

        rows.append(row)
        if out_csv:
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    return pd.DataFrame(rows)


def summarise(df, name):
    cols = ["recall@5", "rr", "em", "f1"]
    s = {"pipeline": name, "n": len(df)}
    for c in cols:
        if c in df:
            s["MRR" if c == "rr" else c] = round(float(df[c].mean()), 4)
    for c in ("chrf_query", "chrf_answer", "bertscore_f1"):
        if c in df and df[c].notna().any():
            s[c] = round(float(df[c].mean()), 4)
    return s


def correlation_report(df, x="chrf_query", y="f1", threshold=RQ2_RHO_THRESHOLD):
    """RQ2: test the exposé's pre-registered hypothesis (Spearman rho > 0.3)."""
    from scipy.stats import pearsonr, spearmanr
    sub = df[[x, y]].dropna()
    if len(sub) < 3 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return {"n": int(len(sub)),
                "note": f"cannot correlate: {x} has {sub[x].nunique()} distinct "
                        f"value(s), {y} has {sub[y].nunique()}. Needs >=2 in both."}
    pr, pp = pearsonr(sub[x], sub[y])
    sr, sp = spearmanr(sub[x], sub[y])
    return {"n": int(len(sub)), "pearson_r": round(float(pr), 4),
            "pearson_p": float(f"{pp:.4g}"), "spearman_rho": round(float(sr), 4),
            "spearman_p": float(f"{sp:.4g}"),
            "hypothesis_rho_gt_0.3": bool(sr > threshold and sp < 0.05)}
