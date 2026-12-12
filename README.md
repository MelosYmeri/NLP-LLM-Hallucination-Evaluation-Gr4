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
├── assets/                  # Logo and images used in this README
├── data/
│   ├── raw/                 # Original datasets (downloaded by the notebooks, not committed)
│   └── processed/           # Cleaned and sampled question sets used in the experiments
├── notebooks/               # Jupyter / Colab notebooks, one per project stage
├── src/hallucination_eval/  # Reusable Python package (data loading, generation, metrics, taxonomy)
├── tests/                   # Automated tests (pytest)
├── results/
│   ├── figures/             # Plots used in the README and paper
│   └── tables/              # CSV tables with metrics and model outputs
├── paper/                   # IEEE-format project report
├── config.yaml              # Central experiment settings (models, sample sizes, seeds)
├── requirements.txt         # Python dependencies
└── pyproject.toml           # Makes src/ installable with `pip install -e .`
```

## 3. Installation and usage

### Option A – Google Colab (recommended, free GPU)

1. Open a notebook from `notebooks/` in Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the first cell. It clones this repository and installs the dependencies:

```bash
!git clone https://github.com/<github-user>/NLP-LLM-Hallucination-Evaluation-Gr4.git
%cd NLP-LLM-Hallucination-Evaluation-Gr4
!pip install -q -r requirements.txt
!pip install -q -e .
```

### Option B – Local Jupyter

```bash
git clone https://github.com/<github-user>/NLP-LLM-Hallucination-Evaluation-Gr4.git
cd NLP-LLM-Hallucination-Evaluation-Gr4
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
jupyter notebook
```

Small models (≤ 1.5B parameters) run on a laptop CPU or Apple Silicon. Larger models need a GPU.

### Running the tests

```bash
pytest -q
```

## 4. Dataset *(to be completed)*

| Property | Value |
|---|---|
| Source | *(to be completed)* |
| Number of questions | *(to be completed)* |
| Attributes | *(to be completed)* |
| Size | *(to be completed)* |

## 5. Methodology *(to be completed)*

1. Data loading and sampling
2. Answer generation with open LLMs
3. Automatic correctness scoring
4. Hallucination taxonomy and error labelling
5. Analysis of causes

## 6. Results and discussion *(to be completed)*

## 7. Conclusions *(to be completed)*

## 8. References *(to be completed)*
