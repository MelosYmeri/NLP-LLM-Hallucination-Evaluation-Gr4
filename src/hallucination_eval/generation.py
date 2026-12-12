"""Answer generation with open Hugging Face chat models.

Design choices (explained in the README):
* Greedy decoding (no sampling) so every run gives the same answers.
* One fixed instruction for all models: answer briefly, or say "I don't know".
  This lets us separate honest abstentions from hallucinations.
* Batched generation with questions sorted by length, so padding (wasted
  computation) is minimal.
* The average log-probability of the generated tokens is stored as the model's
  confidence, to test whether hallucinations are produced with high confidence.
* Results are cached per model as CSV: a finished model is never re-run.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

SYSTEM_PROMPT = (
    "You are a factual question answering assistant. Answer the question with a short "
    "answer of a few words only, without explanation. If you do not know the answer, "
    "reply exactly: I don't know."
)


def model_slug(model_name: str) -> str:
    """File-system friendly name, e.g. 'Qwen/Qwen2.5-0.5B-Instruct' -> 'Qwen2.5-0.5B-Instruct'."""
    return model_name.split("/")[-1].replace(" ", "_")


def select_device() -> str:
    """Pick the fastest available device: CUDA GPU, Apple Silicon (MPS) or CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_model_path(model_name: str) -> str:
    """Use a manually downloaded copy in models/<model-name>/ if it exists.

    Example: Qwen/Qwen2.5-1.5B-Instruct -> models/Qwen2.5-1.5B-Instruct/
    (must contain config.json, the tokenizer files and model.safetensors).
    Otherwise the model is downloaded from the Hugging Face Hub.
    """
    from .config import REPO_ROOT

    local_dir = REPO_ROOT / "models" / model_slug(model_name)
    if (local_dir / "config.json").exists() and any(local_dir.glob("*.safetensors")):
        print(f"Using local model files from {local_dir}")
        return str(local_dir)
    return model_name


def load_model(model_name: str, device: Optional[str] = None):
    """Load tokenizer and model. Half precision on GPU/MPS halves the memory use."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or select_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    model_name = resolve_model_path(model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"  # decoder-only models must be padded on the left
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    import transformers
    from packaging.version import Version

    # newer transformers versions renamed the argument from torch_dtype to dtype
    dtype_arg = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(model_name, **{dtype_arg: dtype})
    model.to(device)
    model.eval()
    return tokenizer, model, device


def build_prompt(tokenizer, question: str) -> str:
    """Format a question with the model's chat template (fallback: plain text)."""
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{SYSTEM_PROMPT}\n\nQuestion: {question}\nAnswer:"


def clean_generation(text: str) -> str:
    """Keep only the first line and remove a leading 'Answer:' label."""
    text = text.strip()
    first_line = text.splitlines()[0] if text else ""
    if first_line.lower().startswith("answer:"):
        first_line = first_line[len("answer:"):]
    return first_line.strip()


def generate_answers(
    questions: List[str],
    tokenizer,
    model,
    device: str,
    max_new_tokens: int = 32,
    batch_size: int = 16,
    show_progress: bool = True,
) -> List[Dict[str, float | str]]:
    """Generate one answer per question, in the original order.

    Returns a list of dicts with the cleaned prediction, the raw output, the
    mean / minimum token log-probability and the number of generated tokens.
    """
    import torch

    prompts = [build_prompt(tokenizer, q) for q in questions]
    order = np.argsort([len(p) for p in prompts])  # similar lengths -> less padding
    results: List[Optional[Dict]] = [None] * len(prompts)

    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    for batch_idx in tqdm(batches, desc="Generating", disable=not show_progress):
        batch_prompts = [prompts[i] for i in batch_idx]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

        token_logprobs = model.compute_transition_scores(output.sequences, output.scores, normalize_logits=True)
        generated = output.sequences[:, inputs["input_ids"].shape[1] :]

        for row, original_index in enumerate(batch_idx):
            tokens = generated[row]
            logprobs = token_logprobs[row]
            # keep tokens up to (not including) the first end-of-sequence / padding token
            stop_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
            length = len(tokens)
            for pos, tok in enumerate(tokens.tolist()):
                if tok in stop_ids:
                    length = pos
                    break
            valid = logprobs[:length].float().cpu().numpy()
            raw_text = tokenizer.decode(tokens[:length], skip_special_tokens=True)
            results[original_index] = {
                "prediction": clean_generation(raw_text),
                "raw_output": raw_text.strip(),
                "mean_logprob": float(valid.mean()) if length else float("nan"),
                "min_logprob": float(valid.min()) if length else float("nan"),
                "n_tokens": int(length),
            }
    return results  # type: ignore[return-value]


def run_generation(
    questions: pd.DataFrame,
    model_name: str,
    output_dir: Path,
    max_new_tokens: int = 32,
    batch_size: int = 16,
    device: Optional[str] = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Generate answers for every question with one model and cache them as CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"generations_{model_slug(model_name)}.csv"

    if out_file.exists() and not overwrite:
        cached = pd.read_csv(out_file)
        if set(questions["qid"]).issubset(set(cached["qid"])):
            print(f"[cache] {model_name}: using {out_file.name}")
            return cached[cached["qid"].isin(questions["qid"])].reset_index(drop=True)

    tokenizer, model, device = load_model(model_name, device)
    print(f"Model {model_name} loaded on {device}")

    start = time.perf_counter()
    outputs = generate_answers(
        questions["question"].tolist(), tokenizer, model, device, max_new_tokens, batch_size
    )
    elapsed = time.perf_counter() - start

    result = pd.DataFrame(outputs)
    result.insert(0, "qid", questions["qid"].values)
    result.insert(1, "model", model_name)
    result["seconds_per_question"] = round(elapsed / max(len(questions), 1), 4)
    result["device"] = device
    result.to_csv(out_file, index=False)
    print(f"{model_name}: {len(result)} answers in {elapsed:.1f}s -> {out_file.name}")

    # free memory before the next model is loaded
    del model, tokenizer
    gc.collect()
    try:
        import torch

        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    except Exception:
        pass
    return result
