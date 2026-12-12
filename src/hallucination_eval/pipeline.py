"""End-to-end pipeline, usable from the command line or from notebooks.

    python -m hallucination_eval.pipeline                   # full run from config.yaml
    python -m hallucination_eval.pipeline --sample 20       # quick demo run
    python -m hallucination_eval.pipeline --stage evaluate  # only one stage

Stages: prepare -> generate -> evaluate -> analyze
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .analysis import compute_all_tables, save_all_plots, save_tables
from .config import ensure_dirs, load_config, set_seed
from .data import build_question_set, describe_questions, load_questions, save_questions
from .generation import model_slug, run_generation
from .metrics import score_dataframe
from .taxonomy import add_taxonomy, build_annotation_sample

QUESTIONS_FILE = "questions.csv"
SCORED_FILE = "scored_answers.csv"


def stage_prepare(config: Dict[str, Any], sample_size: Optional[int] = None) -> pd.DataFrame:
    data_cfg = config["data"]
    n = sample_size if sample_size is not None else data_cfg["sample_size_per_dataset"]
    questions = build_question_set(
        data_cfg["datasets"], config["paths"]["raw_data"], n, config["seed"], data_cfg.get("popularity_bins", 5)
    )
    save_questions(questions, config["paths"]["processed_data"] / QUESTIONS_FILE)
    describe_questions(questions).to_csv(config["paths"]["tables"] / "dataset_description.csv", index=False)
    print(f"Prepared {len(questions)} questions:\n{questions['dataset'].value_counts().to_string()}")
    return questions


def stage_generate(config: Dict[str, Any], models: Optional[List[str]] = None, overwrite: bool = False) -> pd.DataFrame:
    questions = load_questions(config["paths"]["processed_data"] / QUESTIONS_FILE)
    gen_cfg = config["generation"]
    outputs = []
    for model_name in models or config["models"]:
        outputs.append(
            run_generation(
                questions,
                model_name,
                config["paths"]["tables"],
                max_new_tokens=gen_cfg["max_new_tokens"],
                batch_size=gen_cfg["batch_size"],
                overwrite=overwrite,
            )
        )
    return pd.concat(outputs, ignore_index=True)


def stage_evaluate(config: Dict[str, Any], models: Optional[List[str]] = None) -> pd.DataFrame:
    tables_dir = config["paths"]["tables"]
    questions = load_questions(config["paths"]["processed_data"] / QUESTIONS_FILE)
    generations = []
    for model_name in models or config["models"]:
        path = tables_dir / f"generations_{model_slug(model_name)}.csv"
        if path.exists():
            generations.append(pd.read_csv(path))
        else:
            print(f"[skip] no generations for {model_name} ({path.name})")
    if not generations:
        raise FileNotFoundError("No generation files found. Run the generate stage first.")

    merged = pd.concat(generations, ignore_index=True).merge(questions, on="qid", how="inner")
    merged["prediction"] = merged["prediction"].fillna("").astype(str)
    scored = add_taxonomy(score_dataframe(merged))

    out = scored.copy()
    out["answers"] = out["answers"].apply(json.dumps)
    out.to_csv(tables_dir / SCORED_FILE, index=False)
    build_annotation_sample(scored, n=config.get("annotation_sample_size", 60), seed=config["seed"]).assign(
        answers=lambda d: d["answers"].apply(json.dumps)
    ).to_csv(tables_dir / "annotation_sample.csv", index=False)
    print(f"Scored {len(scored)} answers -> {SCORED_FILE}")
    return scored


def load_scored(config: Dict[str, Any]) -> pd.DataFrame:
    from .data import parse_answer_list

    df = pd.read_csv(config["paths"]["tables"] / SCORED_FILE)
    df["answers"] = df["answers"].apply(parse_answer_list)
    df["prediction"] = df["prediction"].fillna("").astype(str)
    return df


def stage_analyze(config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    scored = load_scored(config)
    tables = compute_all_tables(scored, config["data"].get("popularity_bins", 5))
    save_tables(tables, config["paths"]["tables"])
    save_all_plots(scored, tables, config["paths"]["figures"])
    print(tables["summary"].to_string(index=False))
    return tables


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="LLM hallucination evaluation pipeline")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--stage", default="all", choices=["all", "prepare", "generate", "evaluate", "analyze"])
    parser.add_argument("--sample", type=int, default=None, help="questions per dataset (overrides config)")
    parser.add_argument("--models", nargs="*", default=None, help="model names (overrides config)")
    parser.add_argument("--overwrite", action="store_true", help="re-generate even if cached")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    ensure_dirs(config)
    set_seed(config["seed"])

    if args.stage in ("all", "prepare"):
        stage_prepare(config, args.sample)
    if args.stage in ("all", "generate"):
        stage_generate(config, args.models, args.overwrite)
    if args.stage in ("all", "evaluate"):
        stage_evaluate(config, args.models)
    if args.stage in ("all", "analyze"):
        stage_analyze(config)


if __name__ == "__main__":
    main()
