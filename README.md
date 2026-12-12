<table border="0">
  <tr>
    <td>
      <img src="assets/University_of_Prishtina_logo.svg" width="250" alt="University of Prishtina logo">
    </td>
    <td>
      <h1>University of Prishtina "Hasan Prishtina"</h1>
      <h2>Faculty of Electrical and Computer Engineering</h2>
      <p>Computer and Software Engineering – Master Program</p>
      <p><b>Course:</b> Natural Language Processing (NLP), 2026/27</p>
      <p><b>Professor:</b> Prof. Asst. Dr. Mërgim H. HOTI</p>
    </td>
  </tr>
</table>

# Evaluating Hallucination in Large Language Models for Factual Question Answering

**Topic Nr. 25 – Group 4**

| Student | Role |
|---|---|
| Festina Klinaku | Co-author |
| Melos Ymeri | Co-author |

---

## 1. Project overview

Large Language Models (LLMs) often produce answers that sound fluent but are factually wrong or invented. This is called *hallucination*. In this project we build an evaluation framework that measures:

- **How often** open LLMs hallucinate on factual questions (hallucination rate).
- **Why** they hallucinate, by grouping errors into a small hallucination taxonomy and relating them to question and entity properties (for example, how popular the entity in the question is).

**Main contribution:** a small, reproducible hallucination benchmark and error taxonomy for open, freely available LLMs that run on a single free GPU (Google Colab).

> Sections marked *(to be completed)* are filled in as the project progresses.

## 2. Repository structure

```
.
├── assets/                          # Logo and images used in this README
├── data/
│   ├── raw/                         # Original dataset files (test.tsv, validation-00000-of-00001.parquet)
│   └── processed/questions.csv      # Cleaned and sampled questions used in the experiments
├── notebooks/
│   ├── 01_data_preparation.ipynb    # download, clean, sample PopQA + NQ-Open
│   ├── 02_answer_generation.ipynb   # generate answers with every model
│   ├── 03_evaluation_and_taxonomy.ipynb  # scoring + hallucination categories
│   └── 04_analysis_and_results.ipynb     # tables and figures
├── src/hallucination_eval/
│   ├── config.py                    # config.yaml loading, seeds, folders
│   ├── data.py                      # dataset download, cleaning, sampling
│   ├── generation.py                # batched answer generation + confidence scores
│   ├── metrics.py                   # exact match, token F1, contains match, abstention
│   ├── taxonomy.py                  # hallucination categories + manual agreement check
│   ├── analysis.py                  # result tables and plots
│   └── pipeline.py                  # end-to-end runner (command line)
├── tests/                           # Automated tests (pytest)
├── results/
│   ├── figures/                     # Plots used in the README and paper
│   └── tables/                      # Model answers, scores and metric tables (CSV)
├── paper/                           # IEEE-format project report
├── config.yaml                      # Datasets, sample size, models, generation settings
├── requirements.txt                 # Python dependencies
└── pyproject.toml                   # Makes src/ installable with `pip install -e .`
```

## 3. Installation and usage

### Option A – Google Colab (recommended, free GPU)

1. Open a notebook from `notebooks/` in Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the first cell. It clones this repository and installs the dependencies:

```bash
!git clone https://github.com/MelosYmeri/NLP-LLM-Hallucination-Evaluation-Gr4.git
%cd NLP-LLM-Hallucination-Evaluation-Gr4
!pip install -q -r requirements.txt
!pip install -q -e .
```

### Option B – Local Jupyter

```bash
git clone https://github.com/MelosYmeri/NLP-LLM-Hallucination-Evaluation-Gr4.git
cd NLP-LLM-Hallucination-Evaluation-Gr4
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
jupyter notebook
```

Small models (≤ 1.5B parameters) run on a laptop CPU or Apple Silicon. Larger models need a GPU.

### Running the project

1. Make sure the two dataset files are in `data/raw/` (they are included in the repository; sources in [Dataset](#4-dataset)).
2. Run the notebooks in order (`01` → `04`). The models are downloaded automatically from the Hugging Face Hub the first time (internet needed).

The same steps can be run from the command line:

```bash
python -m hallucination_eval.pipeline              # full run with config.yaml
python -m hallucination_eval.pipeline --sample 20  # quick demo: 20 questions per dataset
python -m hallucination_eval.pipeline --stage analyze  # only re-create tables and figures
```

### Running the tests

```bash
pytest -q
```

## 4. Dataset

Two public factual question answering benchmarks from the Hugging Face Hub are used.

| Property | PopQA | NQ-Open |
|---|---|---|
| Source | [akariasai/PopQA](https://huggingface.co/datasets/akariasai/PopQA) (`test.tsv`) | [google-research-datasets/nq_open](https://huggingface.co/datasets/google-research-datasets/nq_open) (`nq_open/validation-00000-of-00001.parquet`) |
| Origin | Wikidata facts turned into questions (Mallen et al., 2023) | Real Google search queries (Kwiatkowski et al., 2019) |
| Questions (original) | 14,267 | 3,610 |
| Questions after cleaning | 13,068 (duplicate questions removed) | 3,610 |
| Attributes | 17 (question, accepted answers, subject, relation, subject popularity, Wikidata ids, …) | 2 (question, accepted answers) |
| File size | 5.2 MB | 0.2 MB |
| Used for | *Why* analysis: entity popularity and relation type | Realistic open-domain questions |

**Why these two datasets:** both have short gold answers with aliases, so correctness can be checked automatically. PopQA additionally stores how popular the subject entity is (Wikipedia page views), which lets us test whether models hallucinate more about rare entities.

**Getting the data:** both original files are included in `data/raw/` (`test.tsv` and `validation-00000-of-00001.parquet`), downloaded from the links above. Notebook `01` reads them with `pd.read_csv(..., sep="\t")` and `pd.read_parquet(...)`.

## 5. Methodology *(to be completed)*

1. Data loading and sampling
2. Answer generation with open LLMs
3. Automatic correctness scoring
4. Hallucination taxonomy and error labelling
5. Analysis of causes

## 6. Results and discussion *(to be completed)*

## 7. Comparison with larger models (published results)

The models in this project (0.5B–1.7B parameters) were chosen because they run on a laptop. Much larger models cannot be run locally, so their results are taken from the literature below. **These numbers are reference points, not a direct ranking:** the published studies use different prompts (often few-shot examples), different answer scoring (usually strict exact match or an LLM grader) and, for the newest models, a different and harder dataset.

### 7.1 Same datasets (PopQA, NQ-Open)

| Model | Parameters | Dataset | Setting | Accuracy | Source |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct *(ours)* | 0.5B | PopQA | zero-shot, lenient match | 9.3% | this project |
| Qwen2.5-1.5B-Instruct *(ours)* | 1.5B | PopQA | zero-shot, lenient match | 9.3% | this project |
| SmolLM2-1.7B-Instruct *(ours)* | 1.7B | PopQA | zero-shot, lenient match | 13.0% | this project |
| GPT-Neo 20B | 20B | PopQA | few-shot | 25% | [1] |
| GPT-3 davinci-003 | 175B | PopQA | few-shot | 35% (19% on the 4,000 least popular questions) | [1] |
| Qwen2.5-0.5B-Instruct *(ours)* | 0.5B | NQ-Open | zero-shot, lenient match | 11.0% | this project |
| Qwen2.5-1.5B-Instruct *(ours)* | 1.5B | NQ-Open | zero-shot, lenient match | 15.3% | this project |
| SmolLM2-1.7B-Instruct *(ours)* | 1.7B | NQ-Open | zero-shot, lenient match | 21.0% | this project |
| Gopher | 280B | NQ-Open | zero-shot | 10.1% | [4] |
| GPT-3 | 175B | NQ-Open | zero-shot / one-shot / few-shot | 14.6% / 23.0% / 29.9% | [2] |
| Llama 2 | 70B | NQ-Open | one-shot | 33.0% | [3] |

**Observations**
- Models 100× larger than ours still answer **most PopQA questions incorrectly**. Mallen et al. [1] report that scaling barely helps on rare entities (19% for GPT-3 davinci-003 on the least popular questions), which matches the weak popularity effect we measured.
- On NQ-Open our best small model (21.0%, lenient match) is in the range of much older large models in the zero/one-shot setting. Part of this gap is explained by the scoring: our lenient matching accepts full-sentence answers that strict exact match rejects, and modern small models are trained on more and better data.

### 7.2 Frontier models (different, harder benchmark)

No published PopQA or NQ-Open results were found for current frontier models. These benchmarks are considered saturated, so frontier models are now evaluated on **SimpleQA** [5], a set of 4,326 short factual questions selected to be difficult for GPT-4, and on its cleaned 1,000-question version **SimpleQA Verified** [6].

| Model | Benchmark | Accuracy | Source |
|---|---|---|---|
| GPT-4o-mini | SimpleQA | 8.6% | [5] |
| GPT-4o | SimpleQA | 38.2% | [5] |
| o1-preview | SimpleQA | 42.7% | [5] |
| Claude Opus 5.5 (max effort) | SimpleQA Verified | 72.2% | [7] |
| GPT-6 Astra (max effort) | SimpleQA Verified | 75.6% | [7] |
| Gemini 4 Carbon (high effort) | SimpleQA Verified | 77.7% | [7] |
| **Claude Fable 5.2** (max effort) | SimpleQA Verified | **94.0%** | [7] |

**Observations**
- Frontier models are far more accurate than the small models in this project: the best current model answers 94% of SimpleQA Verified questions correctly.
- High accuracy does not remove hallucination. For Claude Fable 5.2, the majority of its remaining misses on the AA-Omniscience benchmark are wrong answers rather than abstentions (59.3%, compared with 11.4% for Gemini 4 Carbon) [8]. The behaviour studied in this project — answering confidently instead of saying "I don't know" — remains relevant at the frontier.
- SimpleQA questions have been public since 2024, so newer models may have seen them during training; Epoch AI notes the benchmark is not contamination-resistant [7].

## 8. Conclusions *(to be completed)*

## 9. References

[1] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, "When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2023, pp. 9802–9822.

[2] T. Brown *et al.*, "Language Models are Few-Shot Learners," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020. arXiv:2005.14165.

[3] H. Touvron *et al.*, "Llama 2: Open Foundation and Fine-Tuned Chat Models," arXiv:2307.09288, 2023.

[4] J. W. Rae *et al.*, "Scaling Language Models: Methods, Analysis & Insights from Training Gopher," arXiv:2112.11446, 2021.

[5] J. Wei, N. Karina, H. W. Chung, Y. J. Jiao, S. Papay, A. Glaese, J. Schulman, and W. Fedus, "Measuring short-form factuality in large language models," arXiv:2411.04368, 2024.

[6] L. Haas, G. Yona, G. D'Antonio, S. Goldshtein, and D. Das, "SimpleQA Verified," Google DeepMind and Google Research, 2025.

[7] Epoch AI, "SimpleQA Verified benchmark," [Online]. Available: https://epoch.ai/benchmarks/simpleqa-verified (accessed Dec. 12, 2026); scores as reported in "Claude Fable 5.2 is the new best available model," *The Aggregate Digest*, Nov. 2026.

[8] Artificial Analysis, "AA-Omniscience v1.1," as reported in *The Aggregate Digest*, Nov. 2026.

[9] T. Kwiatkowski *et al.*, "Natural Questions: A Benchmark for Question Answering Research," *Trans. Assoc. Comput. Linguistics*, vol. 7, pp. 452–466, 2019.

[10] K. Lee, M.-W. Chang, and K. Toutanova, "Latent Retrieval for Weakly Supervised Open Domain Question Answering," in *Proc. ACL*, 2019.
