"""Smoke test: the package can be imported after `pip install -e .`."""

import hallucination_eval


def test_package_imports():
    assert hallucination_eval.__version__ == "0.1.0"
