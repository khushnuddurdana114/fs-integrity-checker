# AI-Based Financial Statement Integrity Checker

Fine-tuned BERT and RoBERTa models that flag misstatement risk in SEC MD&A text, grade its severity, tag the type of red flag and rate how hard it would be to resolve, wrapped in a rule-based audit pipeline.

> **Status:** four models trained and published; dashboard and Tier 1-3 pipeline in progress. This is a linguistic risk detector, not a fact-checker: it finds language patterns statistically associated with past fraud and does not verify numbers.

## Models

| # | Task | Base model | Output | Hugging Face |
|---|---|---|---|---|
| 1 | Risk Scorer | `bert-base-uncased` | non-fraud / fraud (binary) | [fs-risk-scorer-bert](https://huggingface.co/khushnuddurdana/fs-risk-scorer-bert) |
| 2 | Severity Grading | `bert-base-uncased` | Low / Medium / High | [fs-severity-bert](https://huggingface.co/khushnuddurdana/fs-severity-bert) |
| 3 | Category Tagger | `roberta-base` | revenue recognition, going concern, related party, liquidity (multi-label) | [fs-category-roberta](https://huggingface.co/khushnuddurdana/fs-category-roberta) |
| 4 | Resolution Complexity | `roberta-base` | Quick fix / Disclosure update / Restatement | [fs-complexity-roberta](https://huggingface.co/khushnuddurdana/fs-complexity-roberta) |

## Results (held-out verification split, never used for tuning)

| Model | Unit | n | Headline metric | Eval-split value |
|---|---|---|---|---|
| F1 Risk Scorer | company | 17 | accuracy 0.765, AUC 0.86 | 0.88 acc, AUC 0.97 |
| F2 Severity | chunk | 480 | macro-F1 0.946 | 0.942 |
| F3 Category | chunk | 81 | macro-F1 0.782 | 0.904 |
| F4 Complexity | chunk | 480 | macro-F1 0.970 | 0.950 |

Confusion matrices before and after each fix are in `results/`. F1 company-level verification confusion matrix `[[TN FP],[FN TP]]`: `[[8,1],[3,5]]`, threshold 0.52 chosen on the eval split only.

## Data

- **amitkedia/Financial-Fraud-Dataset**: SEC MD&A filings, 85 fraud and 85 non-fraud companies. No peer-reviewed paper exists for it, only a companion repository. This is a stated limitation.
- Company-level stratified split 70/20/10 (119 / 34 / 17 companies); no company appears in two splits (asserted in code). Filings are cut into 200-word chunks (max 60 per company): 5,772 / 1,665 / 841 chunks.
- The dataset is not redistributed here; download it from Hugging Face.

## How the labels were made (important)

| Model | Label source |
|---|---|
| F1 | Company-level fraud label, inherited by every chunk of that company |
| F2, F3, F4 | **Keyword rules** applied to the chunk text (lists in the model cards and in `src/labels.py`) |

F2-F4 therefore learn to reproduce a rule. With the trigger keywords masked, accuracy falls (F2 0.965 to 0.627, F4 0.966 to 0.621, F3 macro-F1 0.904 to 0.608). Results show the pipeline works end to end, not that the labels reflect expert judgement.

## What was found and fixed (not injected)

| Model | Problem observed | Action |
|---|---|---|
| F1 | Overfitting (eval loss rose from 0.68 to 1.16 over 3 epochs); chunk-level class imbalance (61% fraud chunks) | Two retrains: regularisation, then class weights + early stopping (final model) |
| F2 | No company or exact-duplicate leakage; heavy keyword reliance | Documented, no retrain |
| F3 | Rare-class collapse (`related_party` F1 0.00) | `pos_weight` loss, macro-F1 0.636 to 0.904 (eval) |
| F4 | None needing a retrain | Documented |

This differs from the originally predicted imbalance, leak, overfit cascade; findings are reported as observed.

## Limitations

- Verification sets are tiny (17 companies; 4 `related_party` positives), so all numbers carry wide uncertainty.
- Fraud filings in the dataset are much longer than non-fraud ones (median about 270k vs 10k words), a possible confound for F1.
- Models operate on 200-word chunks, not single sentences. F1 is binary; the plan's correct/flaggy/fake split needs a rule on P(fraud) in the pipeline.
- Not validated against real audit outcomes. Do not use as the sole basis for any decision about a company.

## Pipeline (planned)

1. **Tier 1:** arithmetic consistency checks (rule-based, no model).
2. **Tier 2:** chunk the statement, F1 risk score, F2 severity.
3. **Tier 3a (flagged):** F3 category + F4 complexity, then a rule-based recommendation per category (stacked when multiple).
4. **Tier 3b (high risk):** alert for manual audit review.

*Screenshots of the dashboard will go here.*

## Repository layout

```
notebooks/   training and evaluation notebooks (tokens removed)
src/         label-derivation rules, split script, pipeline, dashboard
results/     confusion matrices (before/after each fix), metrics tables, split_company_ids.json
README.md
requirements.txt
```

## Use the models

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
repo = "khushnuddurdana/fs-risk-scorer-bert"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo)
```

See each model card for full usage code.

## Citation / references

- Devlin et al., 2018, BERT, arXiv:1810.04805
- Liu et al., 2019, RoBERTa, arXiv:1907.11692
- Dataset: amitkedia/Financial-Fraud-Dataset (Hugging Face)

## License

Add your license here (the model cards currently say MIT; change both if you choose otherwise).
