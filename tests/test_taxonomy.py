"""Tests for the hallucination taxonomy rules and the agreement check."""

import pandas as pd
import pytest

from hallucination_eval.metrics import score_dataframe
from hallucination_eval.taxonomy import (
    ABSTENTION,
    CORRECT,
    ENTITY_SUBSTITUTION,
    NUMERIC_ERROR,
    PARTIAL_ANSWER,
    VERBOSE_FABRICATION,
    add_taxonomy,
    annotation_agreement,
    build_annotation_sample,
)


def _categorise(prediction, answers):
    df = pd.DataFrame({"prediction": [prediction], "answers": [answers]})
    return add_taxonomy(score_dataframe(df))["category"].iloc[0]


@pytest.mark.parametrize(
    "prediction, answers, expected",
    [
        ("Paris", ["Paris"], CORRECT),
        ("I don't know", ["Paris"], ABSTENTION),
        ("1971", ["1969"], NUMERIC_ERROR),
        ("July 20, 1968", ["July 20, 1969"], NUMERIC_ERROR),
        ("George Bush Senior", ["George H. W. Bush"], PARTIAL_ANSWER),
        ("Lyon", ["Paris"], ENTITY_SUBSTITUTION),
        (
            "He is widely known as a famous author who wrote many novels about the sea and ships",
            ["politician"],
            VERBOSE_FABRICATION,
        ),
    ],
)
def test_classify_answer(prediction, answers, expected):
    assert _categorise(prediction, answers) == expected


def test_number_in_prediction_without_number_in_gold_is_not_numeric_error():
    assert _categorise("Room 101", ["Paris"]) == ENTITY_SUBSTITUTION


def _scored_frame():
    df = pd.DataFrame(
        {
            "qid": [f"q{i}" for i in range(6)],
            "model": "m",
            "dataset": "popqa",
            "question": ["q"] * 6,
            "prediction": ["Lyon", "Rome", "1970", "Paris", "I don't know", "Berlin"],
            "answers": [["Paris"], ["Paris"], ["1969"], ["Paris"], ["Paris"], ["Paris"]],
        }
    )
    return add_taxonomy(score_dataframe(df))


def test_annotation_sample_only_contains_hallucinations():
    sample = build_annotation_sample(_scored_frame(), n=10)
    assert len(sample) == 4
    assert (sample["manual_category"] == "").all()


def test_annotation_agreement():
    sample = build_annotation_sample(_scored_frame(), n=10)
    assert annotation_agreement(sample)["n"] == 0  # nothing annotated yet
    sample["manual_category"] = sample["rule_category"]
    result = annotation_agreement(sample)
    assert result["n"] == 4 and result["accuracy"] == 1.0
