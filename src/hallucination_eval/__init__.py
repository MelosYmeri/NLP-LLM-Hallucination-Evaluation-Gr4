"""hallucination_eval: tools for measuring hallucination of LLMs on factual QA.

Modules:
    config      - loading config.yaml, seeds, folders
    data        - dataset download, cleaning and sampling (PopQA, NQ-Open)
    generation  - answer generation with Hugging Face chat models
    metrics     - correctness scoring (exact match, token F1, contains match, abstention)
    taxonomy    - hallucination categories, labelling and manual-agreement check
    analysis    - result tables and plots
    pipeline    - end-to-end runner (python -m hallucination_eval.pipeline)
"""

__version__ = "0.1.0"
