"""Generate answers with the Groq-hosted OpenAI gpt-oss-120b model.

The API key is read from the GROQ_API_KEY environment variable. Results use
the same CSV schema as local generation and are saved after each response so
an interrupted run can resume without repeating completed questions.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm.auto import tqdm

from .config import load_config
from .data import load_questions
from .generation import SYSTEM_PROMPT, clean_generation, model_slug

MODEL_NAME = "openai/gpt-oss-120b"
MIN_REQUEST_INTERVAL_SECONDS = 2.1
MAX_COMPLETION_TOKENS = 512
PREVIOUS_COMPLETION_TOKEN_LIMIT = 128


def run_groq_generation(
    questions: pd.DataFrame,
    output_dir: Path,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Generate one API response per question and cache results as a CSV."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Set it in the current terminal session, then rerun."
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError("Groq SDK is missing. Install it with: python -m pip install groq") from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"generations_{model_slug(MODEL_NAME)}.csv"
    requested_qids = questions["qid"].astype(str).tolist()
    requested_set = set(requested_qids)

    if output_file.exists() and not overwrite:
        saved = pd.read_csv(output_file, dtype={"qid": str})
        saved = saved[saved["qid"].isin(requested_set)].drop_duplicates("qid", keep="last")
    else:
        saved = pd.DataFrame()

    saved_by_qid = {
        str(row["qid"]): row
        for row in saved.to_dict("records")
    } if not saved.empty else {}
    retry_qids = set()
    for qid, row in saved_by_qid.items():
        prediction_value = row.get("prediction", "")
        raw_output_value = row.get("raw_output", "")
        prediction = "" if pd.isna(prediction_value) else str(prediction_value).strip()
        raw_output = "" if pd.isna(raw_output_value) else str(raw_output_value).strip()
        try:
            token_count = float(row.get("n_tokens", float("nan")))
        except (TypeError, ValueError):
            token_count = float("nan")
        if not prediction and not raw_output and token_count >= PREVIOUS_COMPLETION_TOKEN_LIMIT:
            retry_qids.add(qid)

    pending_mask = ~questions["qid"].astype(str).isin(saved_by_qid) | questions["qid"].astype(str).isin(retry_qids)
    pending = questions[pending_mask].copy()

    if pending.empty:
        print(f"[cache] {MODEL_NAME}: all {len(requested_qids)} answers already exist in {output_file.name}")
    else:
        client = Groq(api_key=api_key, max_retries=2)
        last_request_start: Optional[float] = None
        print(
            f"Generating {len(pending)} of {len(requested_qids)} questions with {MODEL_NAME} via Groq. "
            f"Completed answers will be checkpointed in {output_file}; token-cap-truncated empty answers are retried."
        )

        for question in tqdm(pending.itertuples(index=False), total=len(pending), desc="Groq API"):
            if last_request_start is not None:
                delay = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - last_request_start)
                if delay > 0:
                    time.sleep(delay)

            last_request_start = time.monotonic()
            started = time.perf_counter()
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": str(question.question)},
                ],
                temperature=0.0,
                reasoning_effort="low",
                include_reasoning=False,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )
            elapsed = time.perf_counter() - started
            raw_output = response.choices[0].message.content or ""
            usage = response.usage
            completion_tokens = getattr(usage, "completion_tokens", None) if usage else None

            saved_by_qid[str(question.qid)] = {
                "qid": str(question.qid),
                "model": MODEL_NAME,
                "prediction": clean_generation(raw_output),
                "raw_output": raw_output.strip(),
                "mean_logprob": float("nan"),
                "min_logprob": float("nan"),
                "n_tokens": int(completion_tokens) if completion_tokens is not None else float("nan"),
                "seconds_per_question": round(elapsed, 4),
                "device": "groq_api",
            }

            checkpoint = pd.DataFrame(
                [saved_by_qid[qid] for qid in requested_qids if qid in saved_by_qid]
            )
            checkpoint.to_csv(output_file, index=False)

    result = pd.DataFrame([saved_by_qid[qid] for qid in requested_qids if qid in saved_by_qid])
    print(f"Saved {len(result)}/{len(requested_qids)} answers -> {output_file}")
    if len(result) != len(requested_qids):
        raise RuntimeError("The cached API file does not contain one answer for every requested question.")
    return result


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate answers through the Groq API.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="ignore any saved API answers and run all questions again",
    )
    args = parser.parse_args(argv)

    config = load_config()
    questions_path = config["paths"]["processed_data"] / "questions.csv"
    if not questions_path.exists():
        raise FileNotFoundError(
            f"{questions_path} was not found. Run the data-preparation notebook or pipeline first."
        )

    questions = load_questions(questions_path)
    run_groq_generation(questions, config["paths"]["tables"], overwrite=args.overwrite)


if __name__ == "__main__":
    main()
