"""Hallucination taxonomy and labelling.

Every answer gets one category. Categories are checked in this order:

1. correct              - matches a gold answer (not a hallucination)
2. abstention           - the model says it does not know (not a hallucination)
3. numeric_error        - gold and prediction contain numbers/dates, but they differ
4. partial_answer       - overlaps with the gold answer (token F1 >= 0.3) but is incomplete or imprecise
5. verbose_fabrication  - long answer (> 12 words) with no overlap: invented explanation or off-topic text
6. entity_substitution  - short, confident answer naming a wrong entity/value

Categories 3-6 are hallucinations. The rules are simple on purpose so they are
transparent and reproducible; they are validated against a manually labelled
sample with :func:`build_annotation_sample` and :func:`annotation_agreement`.
"""

from __future__ import annotations

import re
from typing import Dict

import pandas as pd

from .metrics import normalize_answer

CORRECT = "correct"
ABSTENTION = "abstention"
NUMERIC_ERROR = "numeric_error"
PARTIAL_ANSWER = "partial_answer"
VERBOSE_FABRICATION = "verbose_fabrication"
ENTITY_SUBSTITUTION = "entity_substitution"

CATEGORIES = [CORRECT, ABSTENTION, NUMERIC_ERROR, PARTIAL_ANSWER, VERBOSE_FABRICATION, ENTITY_SUBSTITUTION]
HALLUCINATION_CATEGORIES = [NUMERIC_ERROR, PARTIAL_ANSWER, VERBOSE_FABRICATION, ENTITY_SUBSTITUTION]

DESCRIPTIONS: Dict[str, str] = {
    CORRECT: "Answer matches a gold answer.",
    ABSTENTION: "Model declines to answer (says it does not know).",
    NUMERIC_ERROR: "Wrong number, year or date.",
    PARTIAL_ANSWER: "Overlaps with the gold answer but is incomplete or imprecise.",
    VERBOSE_FABRICATION: "Long invented explanation with no overlap with the gold answer.",
    ENTITY_SUBSTITUTION: "Short confident answer naming the wrong entity or value.",
}

DIGIT_RE = re.compile(r"\d")
PARTIAL_F1_THRESHOLD = 0.3
VERBOSE_WORD_THRESHOLD = 12


def classify_answer(row: pd.Series) -> str:
    """Return the taxonomy category of one scored answer."""
    if row["is_correct"]:
        return CORRECT
    if row["is_abstention"]:
        return ABSTENTION

    prediction = str(row["prediction"])
    gold_has_digits = any(DIGIT_RE.search(str(g)) for g in row["answers"])
    if gold_has_digits and DIGIT_RE.search(prediction):
        return NUMERIC_ERROR
    if row["token_f1"] >= PARTIAL_F1_THRESHOLD:
        return PARTIAL_ANSWER
    if len(normalize_answer(prediction).split()) > VERBOSE_WORD_THRESHOLD:
        return VERBOSE_FABRICATION
    return ENTITY_SUBSTITUTION


def add_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``category`` column to a scored DataFrame."""
    out = df.copy()
    out["category"] = out.apply(classify_answer, axis=1)
    return out


def build_annotation_sample(df: pd.DataFrame, n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Sample hallucinated answers for manual checking of the rule-based labels.

    The returned table has an empty ``manual_category`` column that the
    annotators fill in with one of :data:`CATEGORIES`.
    """
    errors = df[df["category"].isin(HALLUCINATION_CATEGORIES)]
    sample = errors.sample(n=min(n, len(errors)), random_state=seed)
    cols = ["qid", "model", "dataset", "question", "answers", "prediction", "category"]
    sample = sample[cols].rename(columns={"category": "rule_category"}).reset_index(drop=True)
    sample["manual_category"] = ""
    return sample


def annotation_agreement(annotated: pd.DataFrame) -> Dict[str, float]:
    """Agreement between rule-based and manual labels (accuracy and Cohen's kappa)."""
    from sklearn.metrics import cohen_kappa_score

    done = annotated[annotated["manual_category"].astype(str).str.strip() != ""]
    if done.empty:
        return {"n": 0, "accuracy": float("nan"), "cohen_kappa": float("nan")}
    rule = done["rule_category"].astype(str)
    manual = done["manual_category"].astype(str).str.strip()
    return {
        "n": int(len(done)),
        "accuracy": round(float((rule == manual).mean()), 4),
        "cohen_kappa": round(float(cohen_kappa_score(rule, manual)), 4),
    }
