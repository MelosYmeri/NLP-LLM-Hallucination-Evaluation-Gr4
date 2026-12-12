"""Tests for the correctness metrics, including edge cases."""

import pandas as pd
import pytest

from hallucination_eval.metrics import (
    LABEL_ABSTAINED,
    LABEL_CORRECT,
    LABEL_HALLUCINATED,
    contains_match,
    exact_match,
    is_abstention,
    normalize_answer,
    score_answer,
    score_dataframe,
    token_f1,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("The Eiffel Tower!", "eiffel tower"),
        ("  Paris,   France ", "paris france"),
        ("AN apple", "apple"),
        ("", ""),
    ],
)
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected


def test_exact_match_uses_any_alias():
    assert exact_match("politician", ["political leader", "Politician"]) == 1.0
    assert exact_match("painter", ["politician"]) == 0.0


def test_token_f1_partial_overlap():
    assert token_f1("George Washington", ["Washington"]) == pytest.approx(2 / 3)
    assert token_f1("", ["Paris"]) == 0.0


def test_contains_match_whole_words_only():
    assert contains_match("The capital of France is Paris.", ["Paris"]) == 1.0
    # "pol" must not match inside another word
    assert contains_match("He was a police officer", ["pol"]) == 0.0
    # gold answers shorter than 2 characters are ignored (too many false matches)
    assert contains_match("a b c", ["b"]) == 0.0


@pytest.mark.parametrize(
    "text",
    ["I don't know.", "I do not know", "I'm not sure about that", "Unknown", "", "   "],
)
def test_is_abstention_true(text):
    assert is_abstention(text)


@pytest.mark.parametrize("text", ["Paris", "1969", "Barack Obama"])
def test_is_abstention_false(text):
    assert not is_abstention(text)


def test_score_answer_labels():
    assert score_answer("Paris", ["Paris"])["label"] == LABEL_CORRECT
    assert score_answer("I don't know", ["Paris"])["label"] == LABEL_ABSTAINED
    assert score_answer("Lyon", ["Paris"])["label"] == LABEL_HALLUCINATED


def test_correct_answer_is_never_abstention():
    # an answer that is correct but also contains "not sure" stays correct
    result = score_answer("Paris, but I am not sure", ["Paris"])
    assert result["is_correct"] and not result["is_abstention"]


def test_score_dataframe_adds_columns_and_handles_missing_predictions():
    df = pd.DataFrame({"prediction": ["Paris", None], "answers": [["Paris"], ["Rome"]]})
    scored = score_dataframe(df)
    assert {"exact_match", "token_f1", "contains_match", "label"}.issubset(scored.columns)
    assert scored["label"].tolist() == [LABEL_CORRECT, LABEL_ABSTAINED]
