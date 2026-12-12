"""Tests for the generation helpers that do not need a model download."""

from hallucination_eval.generation import SYSTEM_PROMPT, build_prompt, clean_generation, model_slug


class _PlainTokenizer:
    chat_template = None


def test_model_slug():
    assert model_slug("Qwen/Qwen2.5-0.5B-Instruct") == "Qwen2.5-0.5B-Instruct"


def test_clean_generation():
    assert clean_generation("Answer: Paris\nIt is in France.") == "Paris"
    assert clean_generation("  ") == ""


def test_build_prompt_without_chat_template():
    prompt = build_prompt(_PlainTokenizer(), "Who wrote Hamlet?")
    assert SYSTEM_PROMPT in prompt and prompt.endswith("Answer:")
