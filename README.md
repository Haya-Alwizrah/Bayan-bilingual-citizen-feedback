# Bayan — Bilingual Citizen Feedback

An Arabic-English NLP project developed for the SDAIA Academy course to analyze citizen feedback, mask personal information, and retrieve similar service cases.

**SDAIA Academy:** [GitHub](https://github.com/SDAIAAcademy)

## Data

The provided synthetic datasets include 10,984 cleaned feedback records, 4,000 NER sentences, 20,000 historical cases, 150 retrieval queries, and 600 QA examples. Feedback is split by citizen (70/15/15, seed 42) to prevent data leakage.

## Notebooks and Results

| Notebook | Method | Results |
|---|---|---|
| 01 — Preprocessing | Arabic/English cleaning and regex PII masking | PII recall: 100% (60/60) |
| 02 — Topic Classification | TF-IDF + SVM, mBERT, dialect-aware mBERT | Test Macro-F1: 80.77%, 88.27%, 88.26% |
| 03 — Sentiment Analysis | TF-IDF + SVM, mBERT | Test Macro-F1: 88.78%, 90.20% |
| 04 — NER | Fine-tuned mBERT (PERSON, LOCATION, SERVICE) | Test entity F1: 99.92% |
| 05 — Semantic Search | MiniLM, FAISS, CrossEncoder reranking | Test Recall@10: 55.38% → 64.62%; MRR@10: 39.69% → 52.63% |
| 06 — Question Answering | Pretrained XLM-RoBERTa | Test EM: 76.27%; F1: 90.49%; correct no-answer: 40/44 |
| 07 — Main | Load saved models from Google Drive | Arabic and English inference and QA demonstrations |

Dialect-aware mBERT is used for topics, with a Gulf test Macro-F1 of 86.93% compared to 86.33% for standard mBERT.

## How to Run

```bash
git clone https://github.com/Haya-Alwizrah/Bayan-bilingual-citizen-feedback.git
cd Bayan-bilingual-citizen-feedback
pip install -r requirements.txt
```

1. Run notebooks 01–06 in `src/` to prepare data, train/evaluate models, and save the models.
2. Copy the saved folders to Google Drive under `MyDrive/Bayan/models/`: `topic_dialect_aware_mbert`, `sentiment_mbert`, `ner`, `retrieval`, and `qa`.
3. Run `07_Main.ipynb` in Google Colab to analyze feedback and return structured JSON or answer questions.

## Future Improvements

Classification and retrieval are below the required targets, and one NER clitic check failed. Full sliced evaluation, confidence intervals, behavioral tests, and manual error review remain to be completed.

**Tools:** Python, PyTorch, Hugging Face Transformers, scikit-learn, Sentence Transformers, FAISS, pandas, Jupyter.
