"""Blinded human-evaluation sheet export and agreement scoring.

Part of the Hindi RAG thesis pipeline (Krishna Singh, IU International
University of Applied Sciences).
"""

import random

import pandas as pd

from .config import SEED


def export_human_eval(native_df, translate_df, n=50, seed=SEED,
                      sheet_csv="human_eval_sheet.csv", key_csv="human_eval_key.csv"):
    """Build a BLINDED annotation sheet: pipeline labels stripped and rows shuffled.

    The key file maps item_id back to the pipeline and is not opened until after
    annotation, which is what makes the blinding claim in the thesis true.
    """
    rng = random.Random(seed)
    ids = sorted(set(native_df["id"]) & set(translate_df["id"]))
    picked = ids if len(ids) <= n else rng.sample(ids, n)

    records = []
    for src, df in (("native", native_df), ("translate", translate_df)):
        sub = df[df["id"].isin(picked)]
        for _, r in sub.iterrows():
            records.append({
                "question": r["question_hi"],
                "retrieved_context": str(r["context"])[:1200],
                "answer": r["prediction"],
                "_qid": r["id"], "_pipeline": src,
            })
    rng.shuffle(records)
    for i, rec in enumerate(records, 1):
        rec["item_id"] = f"H{i:04d}"

    sheet = pd.DataFrame([{ "item_id": r["item_id"], "question": r["question"],
                            "retrieved_context": r["retrieved_context"],
                            "answer": r["answer"], "faithfulness_1_5": "",
                            "fluency_1_5": "", "relevance_1_5": "", "notes": ""}
                          for r in records])
    key = pd.DataFrame([{"item_id": r["item_id"], "qid": r["_qid"],
                         "pipeline": r["_pipeline"]} for r in records])
    sheet.to_csv(sheet_csv, index=False)
    key.to_csv(key_csv, index=False)
    return sheet, key


def score_human_eval(filled_sheets, key_csv="human_eval_key.csv"):
    """Means with 95% CIs per pipeline, plus inter-annotator agreement.

    `filled_sheets` is a dict {annotator_name: path_to_completed_csv}.
    """
    from scipy import stats
    key = pd.read_csv(key_csv)
    dims = ["faithfulness_1_5", "fluency_1_5", "relevance_1_5"]

    frames = []
    for who, path in filled_sheets.items():
        d = pd.read_csv(path)
        d["annotator"] = who
        frames.append(d[["item_id", "annotator"] + dims])
    long = pd.concat(frames).merge(key, on="item_id")
    for d in dims:
        long[d] = pd.to_numeric(long[d], errors="coerce")

    summary = []
    for pipe, grp in long.groupby("pipeline"):
        row = {"pipeline": pipe, "n_ratings": len(grp)}
        for d in dims:
            vals = grp[d].dropna()
            if len(vals) > 1:
                ci = stats.t.interval(0.95, len(vals) - 1, loc=vals.mean(),
                                      scale=stats.sem(vals))
                row[d] = round(float(vals.mean()), 3)
                row[d + "_ci95"] = f"[{ci[0]:.2f}, {ci[1]:.2f}]"
        summary.append(row)

    agreement = {}
    annotators = sorted(long["annotator"].unique())
    if len(annotators) >= 2:
        from sklearn.metrics import cohen_kappa_score
        for i in range(len(annotators)):
            for j in range(i + 1, len(annotators)):
                a, b = annotators[i], annotators[j]
                for d in dims:
                    pa = long[long.annotator == a][["item_id", d]]
                    pb = long[long.annotator == b][["item_id", d]]
                    m = pa.merge(pb, on="item_id", suffixes=("_a", "_b")).dropna()
                    if len(m) > 1:
                        agreement[f"{a}|{b}:{d}"] = round(float(cohen_kappa_score(
                            m[d + "_a"].round().astype(int),
                            m[d + "_b"].round().astype(int),
                            weights="quadratic")), 3)
    return pd.DataFrame(summary), agreement
