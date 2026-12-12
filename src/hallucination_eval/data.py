"""Dataset loading, cleaning and sampling.

Two public factual QA benchmarks are used and converted into one common schema:

* PopQA (Mallen et al., 2023): entity-centric questions built from Wikidata,
  with the monthly Wikipedia page views of the subject entity (popularity).
* Natural Questions Open (Kwiatkowski et al., 2019; Lee et al., 2019): real
  Google search questions with short reference answers.

Common schema (one row per question):
    qid         unique question id ("popqa-<id>" / "nq-<row>")
    dataset     "popqa" or "nq_open"
    question    question text
    answers     list of accepted gold answers (aliases included)
    relation    PopQA relation type (e.g. "occupation"); "open" for NQ
    popularity  subject entity page views (PopQA only, NaN for NQ)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

COLUMNS = ["qid", "dataset", "question", "answers", "relation", "popularity"]

# Original files, downloaded from the Hugging Face Hub and placed in data/raw/:
#   PopQA:   https://huggingface.co/datasets/akariasai/PopQA/blob/main/test.tsv
#   NQ-Open: https://huggingface.co/datasets/google-research-datasets/nq_open/blob/main/nq_open/validation-00000-of-00001.parquet
POPQA_FILE = "test.tsv"
NQ_OPEN_FILE = "validation-00000-of-00001.parquet"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def parse_answer_list(value: Any) -> List[str]:
    """Turn a JSON string, list or single string into a clean list of answers."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = [value]
        else:
            value = [value]
    answers = []
    seen = set()
    for item in value:
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            answers.append(text)
    return answers


# --------------------------------------------------------------------------- #
# Converters from the raw Hugging Face format to the common schema
# --------------------------------------------------------------------------- #
def convert_popqa(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert raw PopQA rows into the common schema."""
    df = pd.DataFrame(
        {
            "qid": "popqa-" + raw["id"].astype(str),
            "dataset": "popqa",
            "question": raw["question"].astype(str),
            "answers": raw["possible_answers"].apply(parse_answer_list),
            "relation": raw["prop"].astype(str),
            "popularity": pd.to_numeric(raw["s_pop"], errors="coerce"),
        }
    )
    return df[COLUMNS]


def convert_nq_open(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert raw NQ-Open rows into the common schema."""
    df = pd.DataFrame(
        {
            "qid": ["nq-" + str(i) for i in range(len(raw))],
            "dataset": "nq_open",
            "question": raw["question"].astype(str),
            "answers": raw["answer"].apply(parse_answer_list),
            "relation": "open",
            "popularity": np.nan,
        }
    )
    return df[COLUMNS]


# --------------------------------------------------------------------------- #
# Reading the raw files from data/raw
# --------------------------------------------------------------------------- #
def read_popqa(raw_dir: Path) -> pd.DataFrame:
    """Read the original PopQA file (tab-separated)."""
    path = Path(raw_dir) / POPQA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it from the link in README.md (Dataset section).")
    df = pd.read_csv(path, sep="\t")
    return df


def read_nq_open(raw_dir: Path) -> pd.DataFrame:
    """Read the original NQ-Open validation file (parquet)."""
    path = Path(raw_dir) / NQ_OPEN_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it from the link in README.md (Dataset section).")
    df = pd.read_parquet(path)
    return df


def load_dataset_standardized(name: str, raw_dir: Path) -> pd.DataFrame:
    """Read a raw dataset file and convert it into the common schema."""
    if name == "popqa":
        return convert_popqa(read_popqa(raw_dir))
    if name == "nq_open":
        return convert_nq_open(read_nq_open(raw_dir))
    raise ValueError(f"Unknown dataset: {name}")


# --------------------------------------------------------------------------- #
# Cleaning and sampling
# --------------------------------------------------------------------------- #
def clean_questions(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unusable rows: empty questions, no gold answers, duplicates."""
    df = df.copy()
    df["question"] = df["question"].str.strip()
    df = df[df["question"].str.len() > 0]
    df = df[df["answers"].apply(len) > 0]
    df = df.drop_duplicates(subset=["dataset", "question"])
    return df.reset_index(drop=True)


def popularity_bin_labels(popularity: pd.Series, n_bins: int) -> pd.Series:
    """Assign each question to a popularity quantile bin (1 = least popular)."""
    log_pop = np.log10(popularity.clip(lower=1))
    return pd.qcut(log_pop, q=n_bins, labels=list(range(1, n_bins + 1)), duplicates="drop")


def sample_questions(df: pd.DataFrame, n: int, seed: int, n_bins: int = 5) -> pd.DataFrame:
    """Sample ``n`` questions from one dataset.

    PopQA is sampled with equal numbers per popularity bin, so rare (long-tail)
    and very popular entities are equally represented. This is required to study
    how entity popularity affects hallucination. NQ-Open is sampled at random.
    """
    if n is None or n >= len(df):
        return df.reset_index(drop=True)

    if df["popularity"].notna().all() and df["dataset"].iloc[0] == "popqa":
        bins = popularity_bin_labels(df["popularity"], n_bins)
        per_bin = n // bins.nunique()
        parts = [
            group.sample(n=min(per_bin, len(group)), random_state=seed)
            for _, group in df.groupby(bins, observed=True)
        ]
        sampled = pd.concat(parts)
        missing = n - len(sampled)
        if missing > 0:  # top up when n is not divisible by the number of bins
            rest = df.drop(sampled.index)
            sampled = pd.concat([sampled, rest.sample(n=missing, random_state=seed)])
        return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def build_question_set(
    datasets: List[str], raw_dir: Path, sample_size: Optional[int], seed: int, n_bins: int = 5
) -> pd.DataFrame:
    """Load, clean and sample every dataset and combine them into one table."""
    parts = []
    for name in datasets:
        full = clean_questions(load_dataset_standardized(name, raw_dir))
        parts.append(sample_questions(full, sample_size, seed, n_bins))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Saving / loading the processed question set
# --------------------------------------------------------------------------- #
def save_questions(df: pd.DataFrame, path: Path) -> None:
    """Save questions to CSV (answer lists stored as JSON strings)."""
    out = df.copy()
    out["answers"] = out["answers"].apply(json.dumps)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def load_questions(path: Path) -> pd.DataFrame:
    """Load a question CSV written by :func:`save_questions`."""
    df = pd.read_csv(path)
    df["answers"] = df["answers"].apply(parse_answer_list)
    return df


def describe_questions(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics per dataset (used in the README and paper)."""
    rows: List[Dict[str, Any]] = []
    for name, group in df.groupby("dataset"):
        rows.append(
            {
                "dataset": name,
                "questions": len(group),
                "avg_question_words": round(group["question"].str.split().str.len().mean(), 2),
                "avg_gold_answers": round(group["answers"].apply(len).mean(), 2),
                "relation_types": group["relation"].nunique(),
                "median_popularity": group["popularity"].median(),
            }
        )
    return pd.DataFrame(rows)
