"""Build three question-only CSVs (one per OneStopQA question index 0, 1, 2) for testing
how well models guess answers without the text, plus a matching answer key for each.

Source: data/stimuli/adv_texts_with_ids.csv (questions and answers are identical at Adv and Ele;
checked against ele_texts_with_ids.csv). The practice article (article_id 0) is left out.

In the source, answer_A is always the correct answer, so the four answers are shuffled with a
fixed seed. Within each file the correct answer's position is balanced over A-D.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_ADV, SRC_ELE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SEED = 20261130
KEY = ["article_batch", "article_id", "paragraph_id", "onestopqa_question_id"]
ANS = ["answer_A", "answer_B", "answer_C", "answer_D"]
LETTERS = ["A", "B", "C", "D"]

adv = pd.read_csv(SRC_ADV)
ele = pd.read_csv(SRC_ELE)
adv = adv[adv.article_id != 0].copy()

# --- checks: fail loudly rather than build from unexpected data ---
assert len(adv) == 486, len(adv)
assert not adv.duplicated(KEY).any()
assert adv.groupby(KEY[:3]).size().eq(3).all(), "every paragraph should have exactly 3 questions"
m = adv.merge(ele, on=KEY, suffixes=("_adv", "_ele"), validate="one_to_one")
assert len(m) == 486
for c in ["question"] + ANS:
    assert (m[c + "_adv"] == m[c + "_ele"]).all(), f"{c} differs between Adv and Ele"
    assert adv[c].notna().all() and adv[c].str.strip().ne("").all(), f"blank {c}"
for _, r in adv.iterrows():
    assert len(set(r[ANS])) == 4, f"duplicate answers in {r.text_id_with_q}"

# reading order: batch, article (numeric), paragraph
adv = adv.sort_values(["article_batch", "article_id", "paragraph_id"], kind="stable")

rng = np.random.default_rng(SEED)
(OUT / "answer_keys").mkdir(parents=True, exist_ok=True)

for q in (0, 1, 2):
    d = adv[adv.onestopqa_question_id == q].reset_index(drop=True)
    n = len(d)
    assert n == 162 and d.duplicated(KEY[:3]).sum() == 0  # one question per paragraph

    # balanced position of the correct answer, randomly assigned to items
    pos = np.array([i % 4 for i in range(n)])
    rng.shuffle(pos)

    shown, key_rows = [], []
    for i, r in d.iterrows():
        wrong = ["answer_B", "answer_C", "answer_D"]
        rng.shuffle(wrong)
        order = wrong[: pos[i]] + ["answer_A"] + wrong[pos[i]:]  # original labels in shown A-D order
        shown.append({"question": r.question, **{L: r[o] for L, o in zip(LETTERS, order)}})
        key_rows.append({
            "row": i + 1,
            "text_id": f"{r.article_batch}_{r.article_id}_{r.paragraph_id}_{q}",
            "article_batch": r.article_batch,
            "article_id": r.article_id,
            "article_title": r.article_title,
            "paragraph_id": r.paragraph_id,
            "onestopqa_question_id": q,
            "correct": LETTERS[pos[i]],
            **{f"{L}_is_original": o.replace("answer_", "") for L, o in zip(LETTERS, order)},
        })

    shown = pd.DataFrame(shown)
    key = pd.DataFrame(key_rows)
    # sanity: the shown correct letter holds the original correct answer
    for i in range(n):
        assert shown.loc[i, key.loc[i, "correct"]] == d.loc[i, "answer_A"]

    shown.to_csv(OUT / f"questions_q{q}.csv", index=False, encoding="utf-8-sig")
    key.to_csv(OUT / "answer_keys" / f"answer_key_q{q}.csv", index=False, encoding="utf-8-sig")
    print(f"q{q}: {n} questions, correct at", key.correct.value_counts().sort_index().to_dict())
