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

## 7. Conclusions *(to be completed)*

## 8. References *(to be completed)*
