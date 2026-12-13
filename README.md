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

**Main contribution:** a reproducible, model-agnostic hallucination benchmark and error taxonomy. Any causal language model from the Hugging Face Hub can be evaluated by changing one line in `config.yaml`. Three LLMs that fit on a laptop were evaluated locally, and GPT-OSS-120B was evaluated through the Groq API; results for other larger models (20B-280B parameters) are taken from published studies on the same datasets (Section 7).

**Key results (600 questions x 4 models):**
- Lenient accuracy ranges from **10.2% to 37.3%**. GPT-OSS-120B has the highest accuracy, but still hallucinates on **48.5%** of all questions; across all four models, hallucination rates range from **48.5% to 89.7%**.
- **72%-81% of hallucinations are wrong entity substitutions**, such as naming a plausible but incorrect person for a factual question.
- GPT-OSS-120B is more accurate on the most popular PopQA entities (58.3%) than on the rarest (33.3%); its popularity correlation is positive but weak (Spearman rho = 0.165). The three local models show no statistically significant correlation in this sample.
- **Model confidence is a useful but partial signal** for the three local models: token log-probability separates correct answers from hallucinations with AUROC 0.71-0.82. Groq does not provide the log probabilities used by this analysis.
- The rule-based taxonomy agrees with reviewed labels in **88.3%** of a 60-answer sample (Cohen's kappa = 0.61).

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
│   ├── api_generation.py            # resumable generation through Groq API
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

### Run a larger model through the Groq API

The optional API runner evaluates the Groq-hosted `openai/gpt-oss-120b` model on the same processed question set. It reads `GROQ_API_KEY` from the environment and saves responses to `results/tables/generations_gpt-oss-120b.csv`. The API runner checkpoints every response and resumes an incomplete run; it also retries empty responses that hit the earlier token cap. Pass `--overwrite` to start it again from the beginning. API log probabilities are not available, so confidence analysis will not include this model.

In PowerShell, from the repository root, install the dependencies and enter the API key without saving it in the source tree:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
$secureKey = Read-Host "Groq API key" -AsSecureString
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
Remove-Variable secureKey
```

Create a Groq API key at [console.groq.com/keys](https://console.groq.com/keys). Then run the generation and evaluate/analyze all four models together:

```powershell
python -m hallucination_eval.api_generation
python -m hallucination_eval.pipeline --stage evaluate --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct openai/gpt-oss-120b
python -m hallucination_eval.pipeline --stage analyze
Remove-Item Env:GROQ_API_KEY
```

The evaluation and analysis commands overwrite the aggregate tables and figures in `results/`; the per-model generation CSVs remain available. The API runner allows at least 2.1 seconds between calls to stay below the currently published free-tier request rate. The completion-token count includes reasoning tokens and should not be compared directly with the local models' generated-answer token counts.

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

## 5. Methodology

The pipeline has five steps, each implemented in its own module of `src/hallucination_eval/` and its own notebook.

```mermaid
flowchart LR
    A[PopQA + NQ-Open<br/>raw files] --> B[1. Clean & sample<br/>600 questions]
    B --> C[2. Generate answers<br/>3 local models + GPT-OSS-120B API]
    C --> D[3. Score answers<br/>strict + lenient match]
    D --> E[4. Taxonomy<br/>4 hallucination types]
    E --> F[5. Analysis<br/>tables & figures]
```

### 5.1 Data preparation (`data.py`, notebook 01)
- Both datasets are converted to one schema: `qid, dataset, question, answers, relation, popularity`, where `answers` holds **all accepted aliases** (e.g., *Handel*, *G. F. Händel*, *George Frideric Handel*).
- **Cleaning:** empty questions, questions without gold answers and duplicate questions are removed (PopQA 14,267 → 13,068; NQ-Open 3,610 unchanged).
- **Sampling:** 300 questions per dataset with a fixed seed (42). PopQA is sampled **equally from 5 popularity bins** (60 per bin). *Why:* PopQA is dominated by rare entities; a random sample would contain too few popular entities to measure the effect of popularity.

### 5.2 Answer generation (`generation.py`, notebook 02)
| Setting | Value | Why |
|---|---|---|
| Models | Local: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct | Two sizes of one family show the effect of **scale**; a second family shows the effect of the **training recipe**. All fit in laptop memory. |
| Prompt | Same system instruction for all: *answer in a few words; if you do not know, reply "I don't know"* | Allowing an explicit abstention separates honest "I don't know" from hallucination. |
| Decoding | Greedy, max 32 new tokens | Deterministic, reproducible answers; factual answers are short. |
| Precision / device | float16 on Apple Silicon GPU (MPS) or CUDA; float32 on CPU | Halves memory and speeds up generation. |
| Batching | 16 questions per batch, sorted by prompt length | Less padding → less wasted computation. |
| Confidence | Mean and minimum log-probability of the generated tokens | Used to test whether models "know when they don't know". |
| Caching | One CSV per model in `results/tables/` | A finished model is never run twice. |

**API comparison:** GPT-OSS-120B (`openai/gpt-oss-120b`) was run through Groq on the same 600 questions using the shared system prompt. API generation used temperature 0, low reasoning effort and a 512-token completion limit; the responses were evaluated by the same scoring and taxonomy pipeline. Groq does not provide the log probabilities used for confidence analysis. This is a separate hosted model run, not a controlled size-only comparison with the local models.

**Hardware constraint:** in half precision a model needs about 2 bytes per parameter (7B needs about 14 GB, 70B about 140 GB). The larger open models exceeded the laptop memory, so GPT-OSS-120B was evaluated through Groq; results for other large models in Section 7 come from published studies.

### 5.3 Correctness scoring (`metrics.py`, notebook 03)
Every answer is compared with **every gold alias**; the best match counts.

| Metric | Rule | Why |
|---|---|---|
| Exact match (strict) | Normalised answer = normalised alias (lower case, no punctuation/articles) | Standard open-domain QA metric. |
| Contains match (strict) | Alias appears as whole words inside the answer | Chat models answer in full sentences ("The capital is Paris."). |
| Lenient match | Additionally ignores accents (*İstanbul = Istanbul*), plural endings (*emperor = emperors*) and small function words (*of, in, for*); words must still be contiguous | Exact match is known to be too strict for LLM answers. A looser "any order" rule was tested and **rejected** because it accepted wrong answers (*"public companies … financial sector"* for *"public sector"*). |
| Token F1 | Word overlap with the best alias | Measures partial correctness. |
| Abstention | Regex for refusals ("I don't know", "not sure", "unable to answer", …) | Refusals are not hallucinations. |

**Label:** `correct` (any match) → `abstained` (refusal) → otherwise `hallucinated`. Both strict and lenient accuracy are reported.

### 5.4 Hallucination taxonomy (`taxonomy.py`, notebook 03)
Each hallucination gets exactly one type, checked in this order:

| Type | Rule | Example (gold → model) |
|---|---|---|
| `numeric_error` | Gold and answer contain numbers, but they differ | 1997 → *1986* |
| `partial_answer` | Token F1 ≥ 0.3 with a gold answer | Victoria, Australia → *Australia* (too broad) |
| `verbose_fabrication` | Long answer (> 12 words) with no overlap | opera → *"a genre-bending artist known for electronic music…"* |
| `entity_substitution` | Short, confident wrong entity | Otto Preminger → *David Fincher* |

*Why rules and not another LLM as judge:* rules are transparent, free, deterministic and cannot hallucinate themselves. Their reliability is measured explicitly (5.6).

### 5.5 Cause analysis (`analysis.py`, notebook 04)
- **Model size & family:** compare the three models.
- **Entity popularity:** hallucination rate per PopQA popularity bin + Spearman correlation between page views and correctness.
- **Relation type:** accuracy per PopQA relation (director, capital, occupation, …).
- **Confidence:** AUROC of the mean token log-probability for separating correct answers from hallucinations (abstentions excluded).
- **Efficiency:** seconds per question and generated tokens.

### 5.6 Validation of the taxonomy
60 hallucinated answers were sampled at random (seed 42). Each received a reference category – **pre-labelled with an LLM assistant (Claude) and reviewed by the authors**, with the rule-based category hidden during labelling (`notebooks/03`, interactive labelling cell; file `results/tables/annotation_sample_annotated.csv`). Agreement with the rules is measured with accuracy and Cohen's κ.

### 5.7 Testing
57 automated tests (`pytest -q`) cover data conversion, cleaning and sampling, all metrics (including edge cases such as empty answers, accents, plurals, first-name-only matches and false lenient matches), the taxonomy rules, the agreement computation, the analysis tables and the plots.

## 6. Results and discussion

All numbers below come from `results/tables/` and can be reproduced with notebooks 01-04 and, for GPT-OSS-120B, the optional Groq API runner.

### 6.1 How often do the models hallucinate?

| Model | Dataset | Accuracy (lenient) | Accuracy (strict) | Hallucinated | Abstained | Hallucinated when answering |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | PopQA | 9.3% | 9.3% | 90.3% | 0.3% | 90.6% |
| | NQ-Open | 11.0% | 10.0% | 89.0% | 0.0% | 89.0% |
| | **All** | **10.2%** | 9.7% | **89.7%** | 0.2% | 89.8% |
| Qwen2.5-1.5B | PopQA | 9.3% | 9.3% | 74.3% | 16.3% | 88.8% |
| | NQ-Open | 15.3% | 15.0% | 74.3% | 10.3% | 82.9% |
| | **All** | **12.3%** | 12.2% | **74.3%** | 13.3% | 85.8% |
| SmolLM2-1.7B | PopQA | 13.0% | 13.0% | 79.7% | 7.3% | 86.0% |
| | NQ-Open | 21.0% | 20.0% | 70.3% | 8.7% | 77.0% |
| | **All** | **17.0%** | 16.5% | **75.0%** | 8.0% | 81.5% |
| GPT-OSS-120B (Groq API) | PopQA | 37.3% | 37.3% | 44.3% | 18.3% | 54.3% |
| | NQ-Open | 37.3% | 36.7% | 52.7% | 10.0% | 58.5% |
| | **All** | **37.3%** | 37.0% | **48.5%** | 14.2% | 56.5% |

![Answer outcomes per model](results/figures/outcomes_by_model.png)

**Discussion**
- GPT-OSS-120B has the highest accuracy in this run (37.3%), about 20 percentage points above the best local model, SmolLM2-1.7B (17.0%). It still hallucinates on nearly half of all questions. This is an observed comparison between different model families and inference setups, so it does not isolate the effect of model size alone.
- NQ-Open is easier than PopQA for the three local models; GPT-OSS-120B has the same lenient accuracy (37.3%) on both datasets, though its strict accuracy is slightly lower on NQ-Open.
- Lenient vs strict scoring changes overall accuracy by at most 0.5 percentage points for these runs. The high hallucination rate is therefore not an artefact of strict scoring.
- Abstention lowers the hallucination rate without adding knowledge. GPT-OSS-120B abstains on 14.2% of questions and hallucinates on 48.5%; always read hallucination rate together with accuracy and abstention.

### 6.2 Which kinds of hallucination occur?

| Type (% of hallucinations) | Qwen2.5-0.5B | Qwen2.5-1.5B | SmolLM2-1.7B | GPT-OSS-120B (Groq API) |
|---|---|---|---|---|
| Entity substitution | 79.2 | 81.2 | 76.7 | 72.5 |
| Numeric error | 11.7 | 11.2 | 11.8 | 14.4 |
| Partial answer | 4.3 | 7.2 | 4.4 | 12.7 |
| Verbose fabrication | 4.8 | 0.4 | 7.1 | 0.4 |

![Hallucination taxonomy per model](results/figures/taxonomy_by_model.png)

**Discussion:** entity substitution is the largest hallucination category for every model, including GPT-OSS-120B. The API model has a larger share of partial answers (12.7%) than the local models (4.3%-7.2%). These percentages describe the composition of hallucinations, not the proportion of all questions.

### 6.3 Does entity popularity matter? (PopQA)

| Bin | Monthly page views | Qwen2.5-0.5B | Qwen2.5-1.5B | SmolLM2-1.7B | GPT-OSS-120B (Groq API) |
|---|---|---|---|---|---|
| 1 (rarest) | 28-166 | 13.3% | 11.7% | 11.7% | 33.3% |
| 2 | 174-510 | 8.3% | 10.0% | 10.0% | 30.0% |
| 3 | 520-1,642 | 6.7% | 6.7% | 8.3% | 31.7% |
| 4 | 1,714-8,236 | 5.0% | 1.7% | 11.7% | 33.3% |
| 5 (most popular) | >= 9,285 | 13.3% | 16.7% | 23.3% | 58.3% |

*(values = accuracy)* Spearman correlation between page views and correctness is weak and not significant for the local models: rho = 0.105 (p = 0.069) for SmolLM2-1.7B, rho = -0.002 (p = 0.972) for Qwen2.5-0.5B, and rho = 0.018 (p = 0.763) for Qwen2.5-1.5B. For GPT-OSS-120B, the correlation is positive but weak (rho = 0.165, p = 0.004; n = 300).

![Hallucination vs popularity](results/figures/hallucination_vs_popularity.png)

**Discussion:** GPT-OSS-120B performs noticeably better on the most popular bin, but accuracy is similar across bins 1-4. The local models show no clear popularity trend in this 300-question sample. Each bin contains only 60 questions, so small percentage differences represent just a few answers and should be interpreted cautiously.

### 6.4 Which relation types are hardest? (PopQA)
- For the three local models, **country** (43.8%-68.8% accuracy) and **capital** (30.8%-46.2%) are among the easiest relations.
- GPT-OSS-120B also performs best on **country** (87.5%) and **capital** (76.9%). Its lowest accuracy is on **producer** questions (9.8%), followed by screenwriter (16.1%).
- **Discussion:** relation-level results vary substantially by model. The relation groups are small (6-41 questions each), so these percentages are descriptive and should not be treated as precise rankings.

### 6.5 Is confidence a hallucination signal?

| Model | Answered | Mean log-prob (correct) | Mean log-prob (hallucinated) | AUROC |
|---|---|---|---|---|
| Qwen2.5-0.5B | 599 | −0.56 | −0.90 | 0.71 |
| Qwen2.5-1.5B | 520 | −0.28 | −0.79 | 0.82 |
| SmolLM2-1.7B | 552 | −0.29 | −0.60 | 0.79 |

![Confidence distribution](results/figures/confidence_distribution.png)

**Discussion:** for the three local models, hallucinations have lower confidence on average, so token probabilities could be used to flag uncertain answers or trigger retrieval. However, the distributions overlap strongly and many hallucinations are produced with high confidence, so confidence alone cannot prevent them. Groq does not expose the token log probabilities required for this analysis, so GPT-OSS-120B is not included.

### 6.6 Validation of the taxonomy
The rules agree with the reviewed reference labels for **53 of 60** sampled hallucinations (**88.3%, Cohen's κ = 0.61** – substantial agreement). The 7 disagreements show three weaknesses of the rules:
1. answers sharing only one word with the gold answer (*John Ridley* for *John Akomfrah*, *Michael Jackson* for *Jermaine Jackson*, *East River* for *Harlem River*) are counted as `partial_answer` although they are really wrong entities;
2. refusals phrased unusually (*"the page count is not available"*) are counted as hallucinations;
3. synonyms (*British* for *English*) are not recognised as correct.

### 6.7 Efficiency
| Model | Device | Seconds / question | Avg. generated tokens |
|---|---|---|---|
| Qwen2.5-0.5B | Apple MPS | 0.043 | 7.5 |
| Qwen2.5-1.5B | Apple MPS | 0.061 | 4.3 |
| SmolLM2-1.7B | Apple MPS | 0.105 | 9.9 |
| GPT-OSS-120B (Groq API) | Groq API | 0.388 | 51.1 |

The API timing is the measured request time and excludes the 2.1-second spacing between requests. Completion-token counts include reasoning tokens, so they are not directly comparable with the local models' generated-answer token counts. Batching, length sorting, half precision and caching keep the local experiment (1,800 answers) to a few minutes; API generation takes longer because requests are rate limited.

### 6.8 Limitations
- Three small models were run locally; GPT-OSS-120B was accessed through Groq. The hosted API uses a different inference setup, exposes no log probabilities, and includes reasoning tokens in its completion-token usage, so speed, token counts and confidence are not directly comparable with local runs.
- 600 questions, one prompt, greedy decoding.
- Lexical matching cannot recognise all synonyms and paraphrases (slightly underestimates accuracy).
- Taxonomy reference labels were LLM pre-labelled and reviewed by the authors, not created by independent annotators; the validation sample is small (60).

## 7. Comparison with larger models (published results)

The three local models in this project (0.5B-1.7B parameters) were chosen because they run on a laptop. GPT-OSS-120B was evaluated separately through Groq; results for the other larger models below are taken from the literature. **These numbers are reference points, not a direct ranking:** the published studies use different prompts (often few-shot examples), different answer scoring (usually strict exact match or an LLM grader) and, for the newest models, a different and harder dataset.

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

## 8. Conclusions

- Small open LLMs **hallucinate on 74%–90%** of factual questions from PopQA and NQ-Open and **rarely abstain**, even when explicitly allowed to say "I don't know".
- **Most hallucinations (77%–81%) are confident wrong entities of the expected type**, which shows that the models know *what kind* of answer is expected but not the specific fact.
- **Relation type is a much stronger predictor of hallucination than entity popularity** for models of this size; only the most popular entities are clearly easier.
- **Token confidence is a moderate hallucination signal** (AUROC 0.71–0.82): useful for flagging answers, not sufficient to prevent errors.
- Published results show that **models up to 280B parameters still fail on most PopQA questions**, and even frontier models still give wrong answers instead of abstaining (Section 7) – the problem studied here remains relevant at every scale.
- The framework is **model-agnostic and reproducible**; the transparent rule-based taxonomy agrees with reviewed labels in 88% of validated cases.

**Original contribution:** a laptop-reproducible, model-agnostic hallucination benchmark that reports strict and lenient accuracy side by side, separates abstentions from hallucinations, classifies hallucinations into a validated four-type taxonomy, and links them to model size, entity popularity, relation type and confidence.

**Future work:** run the same pipeline on 7B–70B open models with GPU resources, add semantic answer matching (natural language inference), evaluate retrieval-augmented generation, and use confidence scores to decide when a model should abstain or retrieve.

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
