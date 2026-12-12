"""Correctness metrics for short factual answers.

An answer is judged against every gold alias and the best match is kept.

Strict metrics (reported for comparison):
* Exact Match (EM): normalised prediction equals a normalised gold answer.
* Contains match: a normalised gold answer appears as whole words inside the
  prediction. Chat models often answer with a full sentence ("The capital is
  Paris."), so EM alone would wrongly count many correct answers as errors.

Lenient matching (used for the final label). Two extra normalisation steps and
one extra rule, so that answers that are clearly the same are not counted as
hallucinations:
* accents are removed ("İstanbul" = "Istanbul"),
* simple plural/singular folding ("languages" = "language"),
* small function words (of, in, for, ...) are ignored, so "the second Sunday in
  March" matches "the second Sunday of March" and "the Uralic language family"
  matches "Uralic languages". The gold words must still appear next to each other
  in the prediction, so "public companies ... financial sector" does NOT match
  "public sector".

* Token F1: word overlap between prediction and gold (SQuAD definition).
* Abstention: the model says it does not know instead of answering.

Final label per answer: ``correct``, ``abstained`` or ``hallucinated``.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List

import pandas as pd

ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.UNICODE)
PUNCT_TABLE = str.maketrans({ch: " " for ch in string.punctuation})

# small function words ignored by the gold-token coverage rule
STOPWORDS = {"of", "in", "on", "at", "for", "to", "and", "or", "by", "from", "with", "as", "is", "was"}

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


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def normalize_answer(text: str) -> str:
    """Lower-case, remove punctuation, articles and extra whitespace (SQuAD style)."""
    text = str(text).lower().translate(PUNCT_TABLE)
    text = ARTICLES.sub(" ", text)
    return " ".join(text.split())


def strip_accents(text: str) -> str:
    """Remove accents: 'İstanbul' -> 'Istanbul', 'Pelé' -> 'Pele'."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _singular(token: str) -> str:
    """Very simple plural folding: 'languages' -> 'language', 'cities' -> 'city'.
    Tokens starting with a digit are kept ('1940s' is not '1940')."""
    if token[:1].isdigit():
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def lenient_tokens(text: str) -> List[str]:
    """Normalised, accent-free, singular tokens."""
    return [_singular(tok) for tok in normalize_answer(strip_accents(text)).split()]


# --------------------------------------------------------------------------- #
# Strict metrics
# --------------------------------------------------------------------------- #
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
    pred_tokens = lenient_tokens(prediction)
    if not pred_tokens:
        return 0.0
    scores = [_f1(pred_tokens, lenient_tokens(g)) for g in golds if lenient_tokens(g)]
    return max(scores, default=0.0)


def contains_match(prediction: str, golds: Iterable[str], min_chars: int = 2) -> float:
    """1.0 if any gold answer appears as whole words inside the prediction (strict)."""
    pred = f" {normalize_answer(prediction)} "
    for gold in golds:
        norm_gold = normalize_answer(gold)
        if len(norm_gold) >= min_chars and f" {norm_gold} " in pred:
            return 1.0
    return 0.0


# --------------------------------------------------------------------------- #
# Lenient matching
# --------------------------------------------------------------------------- #
def lenient_match(prediction: str, golds: Iterable[str], min_chars: int = 2) -> float:
    """1.0 if, after accent removal, plural folding and dropping small function
    words, a gold answer appears as a contiguous phrase inside the prediction."""
    pred_content = [tok for tok in lenient_tokens(prediction) if tok not in STOPWORDS]
    pred_text = f" {' '.join(pred_content)} "
    for gold in golds:
        gold_content = [tok for tok in lenient_tokens(gold) if tok not in STOPWORDS]
        gold_text = " ".join(gold_content)
        if len(gold_text) >= min_chars and f" {gold_text} " in pred_text:
            return 1.0
    return 0.0


def is_abstention(prediction: str) -> bool:
    """True when the model declines to answer (or produced nothing)."""
    text = str(prediction).strip()
    if not normalize_answer(text):
        return True
    return bool(ABSTENTION_RE.search(text))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_answer(prediction: str, golds: List[str]) -> Dict[str, float | str | bool]:
    """Compute all metrics and the final (lenient) label for one answer."""
    em = exact_match(prediction, golds)
    contains = contains_match(prediction, golds)
    lenient = lenient_match(prediction, golds)
    f1 = token_f1(prediction, golds)

    strict_correct = bool(em or contains)
    correct = bool(strict_correct or lenient)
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
        "lenient_match": lenient,
        "token_f1": round(f1, 4),
        "is_correct_strict": strict_correct,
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
