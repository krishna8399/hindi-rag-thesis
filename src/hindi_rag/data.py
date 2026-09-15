"""Loading XQuAD / MLQA and aligning the parallel corpora.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import json

import pandas as pd


def load_squad_style(path, dataset_name):
    """Parse a SQuAD/XQuAD/MLQA JSON file into a flat DataFrame.

    Keeps the FULL context (the old notebook truncated it at 500 chars) and
    assigns every unique context a stable passage id, which is what makes
    Recall@5 and MRR computable at all.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ctx_ids, rows = {}, []
    for article in data.get("data", []):
        title = article.get("title", "")
        for para in article.get("paragraphs", []):
            context = para.get("context", "")
            if context not in ctx_ids:
                ctx_ids[context] = f"{dataset_name}_p{len(ctx_ids):05d}"
            pid = ctx_ids[context]
            for qa in para.get("qas", []):
                answers = qa.get("answers", [])
                rows.append({
                    "id": qa.get("id"),
                    "question": qa.get("question", ""),
                    "answer": answers[0].get("text", "") if answers else "",
                    "answer_start": answers[0].get("answer_start", -1) if answers else -1,
                    "context": context,
                    "gold_passage_id": pid,
                    "title": title,
                    "dataset": dataset_name,
                })
    passages = [{"id": pid, "text": ctx, "title": ""} for ctx, pid in ctx_ids.items()]
    return pd.DataFrame(rows), passages


def align_parallel_passages(hi_df, en_df, en_passages):
    """Give each English XQuAD passage the SAME id as its Hindi counterpart.

    XQuAD is professionally translated and aligned: both files carry the same
    1,190 question ids in the same order over the same 240 contexts. Sharing one
    id space means Recall@5 and MRR mean exactly the same thing for both
    pipelines -- 'did it retrieve the passage that contains the answer' -- so the
    two numbers are directly comparable. Without this, Pipeline 2 scores 0 by
    construction because its passage ids never match the Hindi gold ids.
    """
    if list(hi_df["id"]) != list(en_df["id"]):
        raise ValueError("XQuAD hi/en rows are not aligned; cannot share ids")
    en_to_hi = dict(zip(en_df["gold_passage_id"], hi_df["gold_passage_id"]))
    remapped = []
    for p in en_passages:
        q = dict(p)
        q["id"] = en_to_hi.get(p["id"], p["id"])
        remapped.append(q)
    en_df = en_df.copy()
    en_df["gold_passage_id"] = hi_df["gold_passage_id"].values
    return en_df, remapped
