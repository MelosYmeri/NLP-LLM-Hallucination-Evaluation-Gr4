"""Tests for result aggregation and plotting on a small synthetic result set."""

import numpy as np
import pandas as pd
import pytest

from hallucination_eval.analysis import (
    compute_all_tables,
    confidence_table,
    save_all_plots,
    summary_table,
)
from hallucination_eval.metrics import score_dataframe
from hallucination_eval.taxonomy import add_taxonomy


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    rows = []
    for model in ["org/model-a", "org/model-b"]:
        for i in range(40):
            correct = i % 2 == 0
            rows.append(
                {
                    "qid": f"q{i}",
                    "model": model,
                    "dataset": "popqa" if i < 30 else "nq_open",
                    "question": f"question {i}",
                    "answers": ["Paris"],
                    "prediction": "Paris" if correct else ("I don't know" if i % 5 == 0 else "Lyon"),
                    "relation": "capital" if i < 30 else "open",
                    "popularity": float(10 ** (i % 6)) if i < 30 else np.nan,
                    "mean_logprob": -0.1 if correct else -1.5 + rng.normal(0, 0.1),
                    "n_tokens": 2,
                    "seconds_per_question": 0.05,
                    "device": "cpu",
                }
            )
    return add_taxonomy(score_dataframe(pd.DataFrame(rows)))


def test_summary_rates_add_up(scored):
    table = summary_table(scored)
    total = table["accuracy"] + table["hallucination_rate"] + table["abstention_rate"]
    assert np.allclose(total, 1.0)
    assert set(table["dataset"]) == {"popqa", "nq_open", "all"}


def test_confidence_separates_correct_from_hallucinated(scored):
    table = confidence_table(scored)
    assert (table["auroc"] > 0.9).all()


def test_compute_all_tables_and_plots(scored, tmp_path):
    tables = compute_all_tables(scored, n_bins=3)
    assert not tables["popularity"].empty
    assert not tables["taxonomy"].empty
    save_all_plots(scored, tables, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 4
