"""hallucination_eval: tools for measuring hallucination of LLMs on factual QA.

Modules are added step by step during the project:
    config      - loading config.yaml
    data        - dataset loading, cleaning and sampling
    generation  - answer generation with Hugging Face models
    metrics     - correctness scoring (exact match, F1, alias matching)
    taxonomy    - hallucination categories and labelling
    analysis    - aggregation and plots
"""

__version__ = "0.1.0"
