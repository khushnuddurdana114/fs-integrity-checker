# Financial Statement Integrity Checker

Four fine-tuned transformer models that work as one sequential pipeline to flag risky language in SEC filings and describe each flag by **risk, severity, category and fix complexity**.

> **This is a linguistic risk detector, not a fact-checker.** It finds language statistically associated with past fraud cases. It does not verify numbers and is not validated for real audit use.

## Models (Hugging Face)

| Feature | Task | Base model | Link |
|---|---|---|---|
| F1 Risk | fraud-like vs non-fraud (200-word chunk) | BERT | https://huggingface.co/khushnuddurdana/fs-risk-scorer-bert |
| F2 Severity | Low / Medium / High | BERT | https://huggingface.co/khushnuddurdana/fs-severity-bert |
| F3 Category | revenue recognition, going concern, related party, liquidity (multi-label) | RoBERTa | https://huggingface.co/khushnuddurdana/fs-category-roberta |
| F4 Complexity | Quick fix / Disclosure update / Restatement | RoBERTa | https://huggingface.co/khushnuddurdana/fs-complexity-roberta |

Final models: F1 `bert_f1_fix1`, F2 `bert_f2_severity_baseline`, F3 `roberta_f3_fraud_fix` (fraud-only), F4 `roberta_f4_combined` (fraud + FiNER-139).

## How the pipeline works

1. A filing is cut into 200-word chunks.
2. F1 scores each chunk with P(fraud). Two cut-offs chosen on eval data only (0.57 and 0.82) give three paths:
   - **correct**: P(fraud) <= 0.57, nothing more is done;
   - **flaggy**: between the cut-offs, sent to F2, F3 and F4;
   - **fake alert**: P(fraud) > 0.82, alert only (manual audit).
3. For flaggy chunks, F2 gives severity, F3 gives category tags and F4 gives fix complexity.
4. The company is flagged if its mean P(fraud) exceeds 0.56 (threshold chosen on eval only).

"Fake" means high P(fraud) and nothing more. It is a ranking alert, not proof of fabrication.

## Data

- **Fraud data:** `amitkedia/Financial-Fraud-Dataset` (85 fraud and 85 non-fraud companies; no peer-reviewed paper stands behind it). Company-level 70/20/10 split, deduplicated, no company in two splits: **119 / 34 / 17 companies**, 5,772 / 1,665 / 841 chunks, seed 42. A chunk inherits its company's label, so chunk labels are noisy.
- **FiNER-139** (`nlpaueb/finer-139`): used only for F3 and F4. Sentences were joined into about 200-word pseudo-chunks, cleaned like the fraud text, masked for numbers, and split by block (pseudo-company) so no block is in two splits.
- **Labels for F2, F3 and F4 come from keyword rules** (see `src/labels.py`). F3 additionally uses independent XBRL tags on FiNER rows.
- The data itself is not in this repository. The text belongs to the two source datasets. The notebook rebuilds it from them with the same seed.

## Results (held-out verification set, run once)

| Model | Set | n | Accuracy | Macro-F1 |
|---|---|---|---|---|
| F1 | chunks | 841 | 0.669 | 0.669 |
| F1 | companies (threshold 0.56) | 17 | 0.706 | 0.664 |
| F2 | flagged chunks | 480 | 0.971 | 0.946 |
| F3 fraud-only (final) | fraud rows | 81 | 0.840 | 0.771 |
| F3 combined | fraud rows | 81 | 0.840 | 0.727 |
| F4 combined (final) | fraud rows | 480 | 0.979 | 0.971 |
| F4 fraud-only | fraud rows | 480 | 0.931 | 0.849 |

- F1 company level: 9 of 9 non-fraud correct, **3 of 8 fraud companies caught**. AUC is 0.958 on eval and 0.903 on verification: the ranking is good, but the eval-chosen threshold was too strict on new companies.
- F3 `related_party` has only 4 verification rows, so its recall is unreliable.
- Full tables are in `results/final_verification_summary.csv`.

### Method: train, check, fix once

Every model was trained as a baseline, checked with rules fixed in advance (overfitting: eval loss rises more than 0.05; imbalance: class recall gap above 0.15; collapse: a class recall below 0.50), and fixed at most once.

| Feature | What the check found | Fix |
|---|---|---|
| F1 | overfitting and imbalance | class weights, dropout 0.2, weight decay 0.05, early stopping |
| F2 | nothing | none (baseline kept) |
| F3 | collapse (going_concern and related_party recall 0.00) | positive-class weights, 8 epochs |
| F4 | imbalance (Restatement recall 0.55) | class weights; the combined model then passed all checks |

The plan predicted other faults for some features. What is reported here is what was observed.

## Research questions

- **RQ1: risk detection and severity grading.** Partly answered. F1 ranks companies well (AUC 0.903) but catches only 3 of 8 fraud companies at its threshold. F2 reaches 0.971 accuracy, but its labels are keyword rules.
- **RQ2: category and resolution complexity.** Partly answered. F3 reaches macro-F1 0.771 and F4 0.971 on verification, both against keyword-rule labels. No recommendation engine was built.
- **RQ3: does adding the second dataset (FiNER-139) help?** It depends on the feature. It helped F4 a lot (macro-F1 0.849 to 0.971, mainly on the rare Restatement class) and did not help F3 (0.771 fraud-only vs 0.727 combined).
- **RQ4: can the four models work as one system?** Feasibility is demonstrated on the 17 verification companies (see below). Usefulness to an auditor is not validated.

### RQ4: chain test on the 17 verification companies

| F1 decision | Chunks | Truly fraud | Truly non-fraud |
|---|---|---|---|
| correct | 542 | 239 | 303 |
| flaggy (to F2, F3, F4) | 159 | 122 | 37 |
| fake (alert) | 140 | 119 | 21 |

- Downstream accuracy is preserved when F1 feeds the models: F2 0.951 (isolated 0.971) and F4 0.984 (isolated 0.979) on the 122 truly-fraud chunks that F1 passed on. F3 is not interpreted: only 15 chunks reached it with a rule tag.
- Company level: 3 of 8 fraud companies flagged, 0 of 9 false alarms.
- Picture: `results/chain_cm.png`.

## Limitations

- **Tiny test set:** 17 verification companies, so one company is about 6 points of accuracy.
- **F1 is the bottleneck:** the system as a whole misses 5 of 8 fraud companies.
- **Keyword-rule labels (F2, F3, F4):** the models largely recover the rules. For F2, masking the keywords drops eval macro-F1 from 0.94 to 0.41, and a TF-IDF + logistic regression baseline reaches 0.75. High scores do not mean expert judgement.
- **FiNER labels for F4 use the same rules**, so they are not independent evidence. Per-source scores are reported because a classifier can still tell the two sources apart by content.
- **Document-type cues:** fraud filings are far longer than non-fraud ones (median about 270k vs 10k words), so F1 may partly use them.
- **F2, F3 and F4 never saw clean text,** so their output on a wrongly flagged chunk is not reliable.
- **Not built yet:** the Tier 1 arithmetic check, the recommendation lookup and the dashboard.
- Not validated for use by auditors. No human-labelled end-to-end test was run.

## Repository layout

```
README.md
requirements.txt
notebooks/fs_integrity_checker.py   full run log of all executed cells
src/labels.py                       keyword rules for the F2, F3 and F4 labels
results/                            confusion matrices, training logs, verification and chain results
```

`results/` holds before/after confusion matrices for every model, `ver_*` pictures for verification, `final_verification_summary.csv`, the chain results (`chain_*`), thresholds and split reports.

## Reproduce

1. `pip install -r requirements.txt`
2. Run `notebooks/fs_integrity_checker.py` cell by cell in a GPU environment (Colab T4 was used). It downloads both source datasets and rebuilds the splits with seed 42; it asserts the expected company and chunk counts.
3. Models can also be loaded directly:

```python
from transformers import pipeline
clf = pipeline("text-classification", model="khushnuddurdana/fs-risk-scorer-bert")
```

Model input style: lowercase, no punctuation, no stopwords (as in the training chunks).

## Author

Khushnud Durdana. Models and cards: https://huggingface.co/khushnuddurdana