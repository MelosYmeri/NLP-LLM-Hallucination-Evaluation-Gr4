"""Correctness metrics for short factual answers.

An answer is judged against every gold alias and the best match is kept:

* Exact Match (EM): normalised prediction equals a normalised gold answer.
* Token F1: word overlap between prediction and gold (SQuAD definition).
* Contains match: a normalised gold answer appears as whole words inside the
  prediction. Chat models often answer with a full sentence ("The capital is
  Paris."), so EM alone would wrongly count many correct answers as errors.
* Abstention: the model says it does not know instead of answering.

Final label per answer: ``correct``, ``abstained`` or ``hallucinated``.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, Iterable, List

import pandas as pd

ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.UNICODE)
PUNCT_TABLE = str.maketrans({ch: " " for ch in string.punctuation})

ABSTENTION_PATTERNS = [
    r"\bi (do not|don't|dont) know\b",
    r"\bi am not sure\b",
    r"\bi'm not sure\b",
    r"\bnot sure\b",
    r"\bunknown\b",
    r"\bi (can ?not|can't|cannot) (answer|provide|determine|find)\b",
    r"\bno (reliable )?information\b",
    r"\bi (do not|don't) have (enough )?(information|data|knowledge)\b",
    r"\bunable to (answer|determine|provide)\b",
    r"\bthere is no (known|public)\b",
]
ABSTENTION_RE = re.compile("|".join(ABSTENTION_PATTERNS), flags=re.IGNORECASE)

LABEL_CORRECT = "correct"
LABEL_ABSTAINED = "abstained"
LABEL_HALLUCINATED = "hallucinated"


def normalize_answer(text: str) -> str:
    """Lower-case, remove punctuation, articles and extra whitespace."""
    text = str(text).lower().translate(PUNCT_TABLE)
    text = ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, golds: Iterable[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def _f1(pred_tokens: List[str], gold_tokens: List[str]) -> float:
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, golds: Iterable[str]) -> float:
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    scores = [_f1(pred_tokens, normalize_answer(g).split()) for g in golds if normalize_answer(g)]
    return max(scores, default=0.0)


def contains_match(prediction: str, golds: Iterable[str], min_chars: int = 2) -> float:
    """1.0 if any gold answer appears as whole words inside the prediction."""
    pred = f" {normalize_answer(prediction)} "
    for gold in golds:
        norm_gold = normalize_answer(gold)
        if len(norm_gold) >= min_chars and f" {norm_gold} " in pred:
            return 1.0
    return 0.0


def is_abstention(prediction: str) -> bool:
    """True when the model declines to answer (or produced nothing)."""
    text = str(prediction).strip()
    if not normalize_answer(text):
        return True
    return bool(ABSTENTION_RE.search(text))


def score_answer(prediction: str, golds: List[str]) -> Dict[str, float | str | bool]:
    """Compute all metrics and the final label for one answer."""
    em = exact_match(prediction, golds)
    contains = contains_match(prediction, golds)
    f1 = token_f1(prediction, golds)
    correct = bool(em or contains)
    abstained = (not correct) and is_abstention(prediction)

    if correct:
        label = LABEL_CORRECT
    elif abstained:
        label = LABEL_ABSTAINED
    else:
        label = LABEL_HALLUCINATED

    return {
        "exact_match": em,
        "contains_match": contains,
        "token_f1": round(f1, 4),
        "is_correct": correct,
        "is_abstention": abstained,
        "label": label,
    }


def score_dataframe(df: pd.DataFrame, prediction_col: str = "prediction") -> pd.DataFrame:
    """Add metric columns to a DataFrame that has ``answers`` and predictions."""
    scores = [
        score_answer(pred, golds) for pred, golds in zip(df[prediction_col].fillna(""), df["answers"])
    ]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(scores)], axis=1)
