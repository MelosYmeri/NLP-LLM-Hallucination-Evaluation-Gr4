"""Aggregation of results and plots.

Main questions answered here:
* How often does each model hallucinate (per dataset)?
* Does hallucination depend on how popular the entity is (PopQA)?
* Which relation types are hardest?
* Which hallucination types are most common?
* Is the model's confidence (token log-probability) a useful hallucination signal?
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import popularity_bin_labels
from .generation import model_slug
from .taxonomy import CATEGORIES, HALLUCINATION_CATEGORIES


def _rates(group: pd.DataFrame) -> pd.Series:
    n = len(group)
    answered = (~group["is_abstention"]).sum()
    hallucinated = (group["label"] == "hallucinated").sum()
    return pd.Series(
        {
            "n": n,
            "accuracy": group["is_correct"].mean(),
            "accuracy_strict": group["is_correct_strict"].mean() if "is_correct_strict" in group else np.nan,
            "hallucination_rate": hallucinated / n if n else np.nan,
            "abstention_rate": group["is_abstention"].mean(),
            "hallucination_rate_when_answering": hallucinated / answered if answered else np.nan,
            "exact_match": group["exact_match"].mean(),
            "token_f1": group["token_f1"].mean(),
        }
    )


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Main results table: one row per model and dataset, plus an 'all' row per model."""
    per_dataset = df.groupby(["model", "dataset"]).apply(_rates, include_groups=False).reset_index()
    overall = df.groupby("model").apply(_rates, include_groups=False).reset_index()
    overall.insert(1, "dataset", "all")
    table = pd.concat([per_dataset, overall], ignore_index=True)
    table["n"] = table["n"].astype(int)
    return table.sort_values(["model", "dataset"]).round(4).reset_index(drop=True)


def popularity_table(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Hallucination rate per entity popularity bin (PopQA only)."""
    pop = df[df["dataset"] == "popqa"].copy()
    if pop.empty:
        return pd.DataFrame()
    pop["popularity_bin"] = popularity_bin_labels(pop["popularity"], n_bins).astype(int)
    table = pop.groupby(["model", "popularity_bin"]).apply(_rates, include_groups=False).reset_index()
    ranges = pop.groupby("popularity_bin")["popularity"].agg(["min", "max"]).reset_index()
    ranges.columns = ["popularity_bin", "min_page_views", "max_page_views"]
    return table.merge(ranges, on="popularity_bin").round(4)


def popularity_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between entity popularity and correctness, per model."""
    from scipy.stats import spearmanr

    rows = []
    for model, group in df[df["dataset"] == "popqa"].groupby("model"):
        rho, p_value = spearmanr(group["popularity"], group["is_correct"].astype(int))
        rows.append({"model": model, "spearman_rho": round(rho, 4), "p_value": p_value, "n": len(group)})
    return pd.DataFrame(rows)


def relation_table(df: pd.DataFrame, min_questions: int = 5) -> pd.DataFrame:
    """Hallucination rate per PopQA relation type (e.g. occupation, capital)."""
    pop = df[df["dataset"] == "popqa"]
    if pop.empty:
        return pd.DataFrame()
    table = pop.groupby(["model", "relation"]).apply(_rates, include_groups=False).reset_index()
    table = table[table["n"] >= min_questions]
    return table.sort_values(["model", "hallucination_rate"], ascending=[True, False]).round(4)


def taxonomy_table(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each taxonomy category per model (rows sum to 1)."""
    counts = pd.crosstab(df["model"], df["category"], normalize="index")
    counts = counts.reindex(columns=[c for c in CATEGORIES if c in counts.columns])
    return counts.round(4).reset_index()


def confidence_table(df: pd.DataFrame) -> pd.DataFrame:
    """How well model confidence separates correct answers from hallucinations.

    Uses only answered questions (abstentions removed). AUROC of 0.5 = confidence
    carries no signal; 1.0 = hallucinations always have lower confidence.
    """
    from sklearn.metrics import roc_auc_score

    rows = []
    answered = df[(df["label"] != "abstained") & df["mean_logprob"].notna()]
    for model, group in answered.groupby("model"):
        y = (group["label"] == "hallucinated").astype(int)
        row = {
            "model": model,
            "n_answered": len(group),
            "mean_conf_correct": group.loc[y == 0, "mean_logprob"].mean(),
            "mean_conf_hallucinated": group.loc[y == 1, "mean_logprob"].mean(),
            "auroc": np.nan,
        }
        if y.nunique() == 2:
            row["auroc"] = roc_auc_score(y, -group["mean_logprob"])
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def efficiency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Average generation time per question and device, per model."""
    cols = ["model", "device", "seconds_per_question", "n_tokens"]
    available = [c for c in cols if c in df.columns]
    return df[available].groupby(["model", "device"]).mean(numeric_only=True).round(4).reset_index()


def compute_all_tables(df: pd.DataFrame, n_bins: int = 5) -> Dict[str, pd.DataFrame]:
    return {
        "summary": summary_table(df),
        "popularity": popularity_table(df, n_bins),
        "popularity_correlation": popularity_correlation(df),
        "relations": relation_table(df),
        "taxonomy": taxonomy_table(df),
        "confidence": confidence_table(df),
        "efficiency": efficiency_table(df),
    }


def save_tables(tables: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _short(model: str) -> str:
    return model_slug(model)


def plot_rates(summary: pd.DataFrame, out_path: Optional[Path] = None):
    data = summary[summary["dataset"] != "all"]
    fig, axes = plt.subplots(1, data["dataset"].nunique(), figsize=(6 * data["dataset"].nunique(), 4), squeeze=False)
    for ax, (dataset, group) in zip(axes[0], data.groupby("dataset")):
        labels = [_short(m) for m in group["model"]]
        x = np.arange(len(labels))
        ax.bar(x - 0.25, group["accuracy"], 0.25, label="Correct")
        ax.bar(x, group["hallucination_rate"], 0.25, label="Hallucinated")
        ax.bar(x + 0.25, group["abstention_rate"], 0.25, label="Abstained")
        ax.set_xticks(x, labels, rotation=15)
        ax.set_ylim(0, 1)
        ax.set_title(f"Answer outcomes – {dataset}")
        ax.set_ylabel("Share of questions")
        ax.legend()
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_popularity(pop_table: pd.DataFrame, out_path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, group in pop_table.groupby("model"):
        ax.plot(group["popularity_bin"], group["hallucination_rate"], marker="o", label=_short(model))
    ax.set_xlabel("Entity popularity bin (1 = rarest, 5 = most popular)")
    ax.set_ylabel("Hallucination rate")
    ax.set_title("Hallucination vs. entity popularity (PopQA)")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_taxonomy(df: pd.DataFrame, out_path: Optional[Path] = None):
    errors = df[df["category"].isin(HALLUCINATION_CATEGORIES)]
    counts = pd.crosstab(errors["model"], errors["category"], normalize="index")
    counts = counts.reindex(columns=[c for c in HALLUCINATION_CATEGORIES if c in counts.columns])
    counts.index = [_short(m) for m in counts.index]
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="barh", stacked=True, ax=ax)
    ax.set_xlabel("Share of hallucinated answers")
    ax.set_title("Hallucination taxonomy per model")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confidence(df: pd.DataFrame, out_path: Optional[Path] = None):
    answered = df[(df["label"] != "abstained") & df["mean_logprob"].notna()]
    models = list(answered["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        group = answered[answered["model"] == model]
        bins = np.linspace(group["mean_logprob"].min(), 0, 25)
        ax.hist(group.loc[group["label"] == "correct", "mean_logprob"], bins=bins, alpha=0.6, label="Correct")
        ax.hist(group.loc[group["label"] == "hallucinated", "mean_logprob"], bins=bins, alpha=0.6, label="Hallucinated")
        ax.set_title(_short(model))
        ax.set_xlabel("Mean token log-probability (confidence)")
        ax.set_ylabel("Answers")
        ax.legend()
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig


def save_all_plots(df: pd.DataFrame, tables: Dict[str, pd.DataFrame], fig_dir: Path) -> None:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_rates(tables["summary"], fig_dir / "outcomes_by_model.png")
    if not tables["popularity"].empty:
        plot_popularity(tables["popularity"], fig_dir / "hallucination_vs_popularity.png")
    plot_taxonomy(df, fig_dir / "taxonomy_by_model.png")
    plot_confidence(df, fig_dir / "confidence_distribution.png")
    plt.close("all")
