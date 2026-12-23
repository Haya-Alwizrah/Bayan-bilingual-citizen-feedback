# Bayan — Model Decisions

## Preprocessing
- Use shared bilingual preprocessing to keep training and inference consistent.
- Normalize Arabic text and digits, remove URLs and emojis, and mask phone numbers, national IDs, and emails using regex.
- Remove missing records and normalized duplicates. PII recall was 100% on the supplied 60-case test set.

## Data Split
- Use a 70/15/15 citizen-grouped split with seed 42 to prevent citizen overlap between training, validation, and test sets.

## Topic and Sentiment
- Use TF-IDF + LinearSVC as the baseline and fine-tune mBERT for both languages.
- Oversample Gulf feedback in the topic training set only.
- Standard and dialect-aware mBERT achieved nearly identical overall topic test Macro-F1 (88.27% and 88.26%). The main notebook uses the dialect-aware model, which achieved 86.93% on the Gulf test subset.
- Use mBERT for sentiment because it outperformed the baseline (90.20% vs. 88.78% test Macro-F1).

## NER
- Fine-tune mBERT using BIO labels to extract PERSON, LOCATION, and SERVICE entities.
- Keep PII placeholders out of the final entity predictions.
- Test entity F1 was 99.92%, but one Arabic clitic check failed.

## Semantic Search
- Use pretrained multilingual MiniLM embeddings and FAISS to retrieve 100 candidates, then rerank them with CrossEncoder and return the top 10.
- Set the no-match threshold using validation queries.
- Reranking improved test Recall@10 from 55.38% to 64.62% and MRR@10 from 39.69% to 52.63%.

## Question Answering
- Use pretrained XLM-RoBERTa SQuAD2 for extractive QA and no-answer handling without fine-tuning.
- Test F1 was 90.49%. Arabic QA remains a qualitative demonstration rather than a labeled evaluation.

## Inference and Limitations
- Load the selected saved models directly from Google Drive to avoid retraining and uploading large files to GitHub.
- Keep evaluation results within the task notebooks. Classification and retrieval targets were not fully met; additional sliced, behavioral, and manual error evaluations remain incomplete.
