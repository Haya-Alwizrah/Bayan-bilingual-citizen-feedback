# Bayan — Bilingual Citizen Feedback Intelligence

Bayan is an Arabic–English NLP project developed for the SDAIA Academy *Natural Language Processing with Transformers* course. It converts unstructured citizen feedback into structured information, protects personal information, identifies the topic and sentiment, extracts named entities, and retrieves similar historical cases. It also provides extractive question answering on service-document contexts.

**SDAIA Academy GitHub repository:** [official SDAIA Academy GitHub](https://github.com/SDAIAAcademy)

## Problem and objective

Public-service feedback arrives in different languages, dialects, and writing styles. Manually reviewing messages makes it difficult to route complaints, understand sentiment, find recurring issues and identify relevant historical cases.

Bayan accepts a citizen message and returns a structured JSON record:

- Masked and normalized text
- Topic and sentiment labels
- PERSON, LOCATION and SERVICE entities with offsets
- Similar historical cases, their resolutions and ranking scores

A separate question answering function accepts a question and a service-document context. It extracts an answer from that context or returns `None` when the model abstains.

## Workflow

```mermaid
flowchart TD
    A[Arabic or English feedback] --> B[Shared preprocessing and PII masking]
    B --> C[Topic classification]
    B --> D[Sentiment classification]
    B --> E[Named entity recognition]
    B --> F[Optional district/date filtering and FAISS retrieval]
    F --> G[CrossEncoder re-ranking]
    C --> H[Structured JSON]
    D --> H
    E --> H
    G --> H
    I[Question and service context] --> J[Extractive QA or null]
```

## Datasets

The course datasets are synthetic teaching data, not actual citizen records. See [data/README_DATA.md](data/README_DATA.md).

| File | Purpose |
|---|---|
| `bayan_feedback.csv` | 12,000 original bilingual feedback records |
| `bayan_feedback_clean.csv` | 10,984 records after v2 normalization, masking and exact duplicate removal |
| `pii_test_set.csv` | 60 labeled PII masking examples |
| `bayan_ner_4000.csv` | 4,000 BIO-annotated NER sentences before deduplication |
| `bayan_cases.csv` | 20,000 historical cases with descriptions and resolutions |
| `bayan_queries.jsonl` | 150 labeled retrieval queries, including 20 unanswerable |
| `bayan_qa_600.jsonl` | 600 extractive QA examples (510 answerable, 90 unanswerable) |
| `qa_smoke_set.json` | 12 independent smoke-check rows, including 3 unanswerable; overlapping main examples are excluded |

Both classifiers share the same citizen-grouped split, approximately 70/15/15. A citizen never appears in more than one split. The same seed (42) and unchanged cleaned dataset reproduce the split in both notebooks. Keep the cleaned dataset unchanged during experiments.

## Models and methods

| Component | Approach |
|---|---|
| Preprocessing | Shared versioned Python module; Arabic normalization, digit normalization, URL/emoji removal, regex PII masking |
| Topic | TF-IDF + LinearSVC vs. mBERT vs. Gulf-oversampled mBERT |
| Sentiment | TF-IDF + LinearSVC vs. mBERT |
| NER | Fine-tuned multilingual BERT token classifier, BIO alignment and training-only clitic examples |
| Retrieval | Multilingual MiniLM embeddings, normalized FAISS inner-product index |
| Re-ranking | Multilingual CrossEncoder; optional bilingual district/date filtering using explicit query metadata |
| QA | Pretrained `deepset/xlm-roberta-base-squad2`, with impossible-answer handling |

Model decisions and evidence are documented in [DECISIONS.md](DECISIONS.md). Gulf oversampling and extractive QA are the project extensions.

## Notebook structure

| Notebook | Purpose |
|---|---|
| `src/01_Preprocessing.ipynb` | Clean data, create grouped split and evaluate PII |
| `src/02_Topic_Classification.ipynb` | Train and compare topic models, including Gulf oversampling |
| `src/03_Sentiment_Analysis.ipynb` | Train and compare sentiment models |
| `src/04_NER.ipynb` | Train NER, validate entities and run Arabic clitic checks |
| `src/05_Semantic_Search_Reranking2.ipynb` | Compare archive retrieval and metadata-aware re-ranking, save index |
| `src/06_Question_Answering.ipynb` | Evaluate answerable/unanswerable QA and save the model |
| `src/07_Main.ipynb` | Load saved models and run the integrated service as JSON |
| `src/08_Evaluation.ipynb` | Sliced metrics, bootstrap CIs, confusion matrices, behavioral tests and error review |

The only shared Python module is `src/preprocessing.py`, which contains the reusable text-preprocessing functions and one grouped train/validation/test split function. CSV cleaning, saving and PII testing are performed directly in notebook 01. Evaluation and retrieval helpers are defined within the notebooks that use them; the main notebook contains the matching inference-only retrieval functions.

## Results and evaluation

### Verified in this revision

The following checks were executed using the supplied datasets and fixed grouped split. **They are not estimates of the new Transformer or FAISS results.**

| Check | Observed result |
|---|---:|
| Official PII masking recall | **60/60 (100%)** |
| PHONE / NATIONAL_ID / EMAIL | 20/20 each |
| Clean feedback records | 10,984 |
| Training / validation / test records | 7,630 / 1,708 / 1,646 |
| Citizen overlap between splits | 0 |
| Topic TF-IDF + LinearSVC validation Macro-F1 | 80.77% |
| Sentiment TF-IDF + LinearSVC validation Macro-F1 | 88.34% |
| Archive district/date parsing | 20,000/20,000 |
| Metadata pool coverage (answerable validation queries; before top-K ranking) | 65/65 |

The following results were recorded in the **earlier repository revision**, before the updated preprocessing and grouped split. They are included only as historical evidence and must not be presented as new held-out results.

| Earlier experiment | Recorded result |
|---|---:|
| Topic TF-IDF / mBERT / dialect-aware mBERT (test Macro-F1) | 79.19% / 87.87% / 88.15% |
| Gulf mBERT / dialect-aware mBERT (test Macro-F1) | 87.18% / 87.64% |
| Sentiment TF-IDF / mBERT (validation Macro-F1) | 86.90% / 89.68% |
| NER test entity-F1 | 99.92% |
| QA test Exact Match / F1 | 76.27% / 90.49% |
| QA correct nulls | 18/20 |
| Archive retrieval, earlier K=100 test (Recall@10 / MRR@10) | 64.62% / 52.63% |

### Requirements to confirm after the new model runs

- At least +8 percentage points Macro-F1 over TF-IDF for classification and improved Gulf-slice score.
- Entity F1 ≥ 0.80 and all clitic tests passing.
- QA correct nulls ≥ 17/20.
- Retrieval Recall@10 ≥ 0.80 and MRR@10 ≥ 0.70.
- Invariance ≥ 95%, MFT ≥ 90%, sliced bootstrap confidence intervals.
- Review 100 errors manually and document the top three recurring fixes.

The notebook code performs these tests; the new neural-model scores, behavioral results and manual review are **pending**. In particular, metadata candidate coverage is not Recall@10 or MRR@10. No new neural scores are claimed here.

## Technologies

Python, Jupyter, PyTorch, Hugging Face Transformers, Datasets, Sentence Transformers, scikit-learn, pandas, NumPy, FAISS, seqeval and Matplotlib.

## How to run

A CUDA GPU is recommended for fine-tuning. Use Python 3.11 or 3.12.

```bash
git clone https://github.com/Haya-Alwizrah/-Bayan-bilingual-citizen-feedback.git
cd -- -Bayan-bilingual-citizen-feedback
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `Set-Location -- -Bayan-bilingual-citizen-feedback` or open the cloned folder in VS Code. In a POSIX shell, `cd -- -Bayan-bilingual-citizen-feedback` avoids treating the leading hyphen as an option.

1. Run notebooks **01–06** in order with the working directory at the project root or `src/`. Notebook 01 reproduces the split using seed 42 and verifies citizen isolation. Notebook 03 compares TF-IDF/SVM and mBERT.
2. Train/select the models using the validation split. Notebooks 02/03 default to `TRAIN_MODELS = True`; use `False` only when the matching v2 checkpoints already exist.
3. Run notebook 07 for integrated inference, and notebook 08 for validation slices and behavioral checks. Restart notebook kernels between training jobs to release GPU memory. Set `USE_GPU = False` in 07 if its models do not fit on GPU.
4. Complete the local 100-error review CSV produced by notebook 08, on validation first. Review citizen text privately and only publish aggregate findings.
5. When model settings are final, set `RUN_FINAL_TEST = True` in the respective evaluation cells and record the actual results. Do not select further settings from the test scores.

The `models/` directory is ignored by Git because Transformer weights are large. Training and saving the models is required before running 07. No model weights are bundled in this repository.

To open the inference notebook:

```bash
make serve
```

Or, on a system without Make:

```bash
jupyter notebook src/07_Main.ipynb
```

This opens the existing notebook; it does not start a separate web application or REST API.

## Example usage

Run the model-loading cells in the main notebook, then:

```python
result = analyze("ضغط المياه ضعيف في شارعنا في الرياض")
print(json.dumps(result, ensure_ascii=False, indent=2))

answer = answer_question(
    "What is the minimum password length?",
    "Passwords must contain at least eight characters including one number."
)
```

## Limitations and future improvements

- Re-run and compare the neural models on the citizen-grouped split. Earlier scores were from a different data split; the old archive retrieval test was also viewed previously. An additional unseen dataset would be required for a genuinely fresh independent final assessment.
- Improve retrieval ranking and no-match behavior. District/date filtering uses an explicitly formatted location/date suffix when available and falls back to semantic retrieval for ordinary unstructured feedback.
- Short or unusual Arabic QA contexts can still cause false abstention; evaluate Arabic QA on a labeled dataset if available.
- Validate NER clitic handling and occasional false-positive SERVICE entities on novel sentences.
- Complete the behavioral and manual error-review requirements, document the final three fixes, and update the results table with actual output.
- The PII fixture measures the supplied PHONE, NATIONAL_ID and EMAIL formats only; 100% fixture recall does not guarantee that all real-world PII is masked.
