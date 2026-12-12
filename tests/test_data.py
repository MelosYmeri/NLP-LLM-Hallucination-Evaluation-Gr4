"""Tests for dataset conversion, cleaning and sampling (no internet needed)."""

import json

import numpy as np
import pandas as pd

from hallucination_eval.data import (
    COLUMNS,
    clean_questions,
    convert_nq_open,
    convert_popqa,
    describe_questions,
    load_questions,
    parse_answer_list,
    sample_questions,
    save_questions,
)


def _raw_popqa(n=50):
    return pd.DataFrame(
        {
            "id": range(n),
            "question": [f"What is the occupation of person {i}?" for i in range(n)],
            "possible_answers": [json.dumps(["politician", "Politician", "pol"])] * n,
            "prop": ["occupation"] * n,
            "s_pop": np.logspace(0, 6, n).astype(int),
        }
    )


def test_parse_answer_list_variants():
    assert parse_answer_list('["a", "b", "A"]') == ["a", "b"]  # duplicates removed (case-insensitive)
    assert parse_answer_list(["x", " ", "y"]) == ["x", "y"]
    assert parse_answer_list("single") == ["single"]
    assert parse_answer_list(None) == []
    assert parse_answer_list(float("nan")) == []


def test_convert_popqa_schema():
    df = convert_popqa(_raw_popqa(5))
    assert list(df.columns) == COLUMNS
    assert df["qid"].iloc[0] == "popqa-0"
    assert df["answers"].iloc[0] == ["politician", "pol"]


def test_convert_nq_open_schema():
    raw = pd.DataFrame({"question": ["who wrote hamlet"], "answer": [["William Shakespeare"]]})
    df = convert_nq_open(raw)
    assert list(df.columns) == COLUMNS
    assert df["relation"].iloc[0] == "open" and np.isnan(df["popularity"].iloc[0])


def test_clean_questions_removes_bad_rows():
    df = convert_popqa(_raw_popqa(3))
    df.loc[1, "question"] = "   "
    df.at[2, "answers"] = []
    df = pd.concat([df, df.iloc[[0]]])  # duplicate
    cleaned = clean_questions(df)
    assert len(cleaned) == 1


def test_popqa_sampling_is_balanced_and_reproducible():
    df = convert_popqa(_raw_popqa(100))
    a = sample_questions(df, 20, seed=1, n_bins=5)
    b = sample_questions(df, 20, seed=1, n_bins=5)
    assert len(a) == 20
    assert a["qid"].tolist() == b["qid"].tolist()
    # every popularity level is represented
    assert a["popularity"].min() < 100 and a["popularity"].max() > 10_000


def test_sample_larger_than_dataset_returns_everything():
    df = convert_popqa(_raw_popqa(10))
    assert len(sample_questions(df, 1000, seed=1)) == 10


def test_save_and_load_roundtrip(tmp_path):
    df = convert_popqa(_raw_popqa(4))
    path = tmp_path / "q.csv"
    save_questions(df, path)
    loaded = load_questions(path)
    assert loaded["answers"].tolist() == df["answers"].tolist()


def test_reading_raw_files(tmp_path):
    from hallucination_eval.data import load_dataset_standardized

    _raw_popqa(5).to_csv(tmp_path / "test.tsv", sep="\t", index=False)
    pd.DataFrame(
        {"question": ["who wrote hamlet"], "answer": [np.array(["William Shakespeare", "Shakespeare"])]}
    ).to_parquet(tmp_path / "validation-00000-of-00001.parquet")

    popqa = load_dataset_standardized("popqa", tmp_path)
    nq = load_dataset_standardized("nq_open", tmp_path)
    assert len(popqa) == 5 and popqa["answers"].iloc[0] == ["politician", "pol"]
    assert nq["answers"].iloc[0] == ["William Shakespeare", "Shakespeare"]


def test_missing_raw_file_gives_clear_error(tmp_path):
    import pytest
    from hallucination_eval.data import read_popqa

    with pytest.raises(FileNotFoundError, match="test.tsv"):
        read_popqa(tmp_path)


def test_describe_questions():
    stats = describe_questions(convert_popqa(_raw_popqa(10)))
    assert stats.loc[0, "questions"] == 10
