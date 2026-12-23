# Bayan — Model decisions

## 1. Preprocessing and privacy
- Use a single versioned bilingual preprocessing module (v2.0.0). Normalize Arabic digits and alef/ya and remove diacritics, URLs and emoji. Keep text casing and punctuation useful for multilingual models, except normalized whitespace.
- Mask PHONE, NATIONAL_ID and EMAIL before passing feedback to models. All 60 official fixture rows passed (20/20 per category). This does not establish universal PII coverage.
- Start from the original feedback file and remove exact normalized duplicates and missing/empty records. The revised clean corpus has 10,984 records.

## 2. Data split and model selection
- Earlier independent row-based topic/sentiment splits allowed near-duplicate citizen messages across sets. Use the same deterministic citizen-grouped split for both tasks (7,630/1,708/1,646 records with 0 overlapping citizens).
- Use seed 42 on the same unchanged clean dataset for both classifiers. Fit vectorizers and models on training data, and select models only with validation Macro-F1.
- The original experiments already inspected some test data. Report that limitation; keep the new data and split settings fixed from this revision and do not tune on final results.

## 3. Topic and sentiment
- Use TF-IDF + LinearSVC as the requested classical baseline rather than the previous logistic regression. Actual grouped-split validation Macro-F1: topic 0.8077; sentiment 0.8834.
- Fine-tune mBERT because it supports both languages and previously obtained strong topic results. Use three epochs, learning rate 2e-5, max length 256 and validation F1 for checkpoint selection. The new scores require retraining.
- Compare an oversampled Gulf training variant against standard mBERT: earlier Gulf test F1 improved from 0.8718 to 0.8764. Oversample only the training set. Select again after the grouped split.

## 4. NER
- Fine-tuned multilingual BERT retains the existing BIO label alignment and strict IOB2 entity-F1. Earlier entity-F1 was 0.9992 on the synthetic data, but one clitic test had a false-positive SERVICE prediction. Add independent training-only clitic examples that do not duplicate held-out sentences; evaluate the original clitic examples again.
- Filter NER predictions overlapping PII placeholder spans during inference. This preserves offsets relative to masked text and prevents treating PHONE/EMAIL/ID markers as locations or services.

## 5. Retrieval
- Maintain the reference multilingual MiniLM and multilingual CrossEncoder for a controlled experiment. The earlier archive experiment with 100 candidates obtained Recall@10 0.6462 and MRR@10 0.5263 on test, below target.
- The historical cases contain explicit district and date metadata. Parse them from the descriptions; map bilingual district and month spellings; filter structured location/date queries to compatible candidates before FAISS and re-ranking. For general feedback without a suffix, use the full index. Gold relevant-case IDs are never read in search.
- Verified on the archive: 20,000/20,000 metadata records parsed; the correct case is present in the pre-top-K metadata pool for 65/65 answerable validation queries. This is a retrieval-pool diagnostic, not Recall@10 or MRR@10.
- Compare unfiltered FAISS, unfiltered two-stage re-ranking, and metadata-aware two-stage search on validation. Calibrate no-match thresholds on validation, save the selected method and versioned index, and report actual held-out metrics after the model runs. Earlier test queries have already been viewed.

## 6. QA
- Retain pretrained XLM-RoBERTa SQuAD2 per the reference. Earlier recorded test F1 was 0.9049, with 18/20 correct nulls; previous short-context integration showed a false abstention. Use a full context for integration examples and measure the official smoke set plus the separately sampled 20 held-out nulls.
- The supplied labeled QA dataset is English; the Arabic example is a qualitative demonstration only. There is no claim of a fully evaluated Arabic QA system.

## 7. Evaluation and manual error review
- Report Accuracy, macro Precision, macro Recall and macro F1. Slice the classification results by language, dialect, gold class and length. Compute 95% percentile macro-F1 intervals using citizen-cluster bootstrap.
- Use independent synthetic behavioral examples for MFT and meaning-preserving transformations for invariance. The threshold checks run in notebook 08.
- Sample up to 100 actual validation errors into a private review CSV. A team member must fill the reasons and proposed fixes; notebook 08 summarizes the completed review. Creating a queue is not manual review.
- All new neural results and behavioral tests remain pending until model training/inference is run. Update this document and README with observed results, including failures, not expected scores.
