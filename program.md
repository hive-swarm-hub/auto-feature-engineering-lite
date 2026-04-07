# Auto Feature Engineering Lite

Write feature engineering code for IEEE-CIS fraud detection. Your features are evaluated by ROC AUC on a fixed LightGBM model.

## Setup

1. **Read the in-scope files**:
   - `features.py` — your feature engineering code. You modify this.
   - `eval/eval.sh` — runs evaluation. Do not modify.
   - `eval/evaluate.py` — trains LightGBM on your features, reports AUC. Do not modify.
   - `prepare.sh` — downloads IEEE-CIS data from Kaggle, creates train/val split. Do not modify.
2. **Run prepare**: `bash prepare.sh` to download the dataset and create temporal train/val splits.
3. **Verify data exists**: Check that `data/` contains `train.parquet` and `val.parquet`.
4. **Initialize results.tsv**: Create `results.tsv` with just the header row.
5. **Run baseline**: `bash eval/eval.sh` to establish the starting score (~0.91 AUC).

## The benchmark

IEEE-CIS Fraud Detection: 590K credit card transactions with 394 columns, ~3.5% fraud rate. The dataset includes transaction features (TransactionAmt, card info, addresses), anonymized V-features (V1-V339), time deltas (D1-D15), and match flags (M1-M9). The data is temporally split — train on early transactions, validate on later ones — so features must generalize across time.

## Experimentation

**What you CAN do:**
- Modify `features.py` — add feature transformations, aggregations, encodings, interactions, etc.
- Use imports: `numpy`, `pandas`, `scipy`, `sklearn.preprocessing`
- Create new columns derived from existing ones
- Drop columns you think are unhelpful

**What you CANNOT do:**
- Modify `eval/`, `prepare.sh`, or `data/`
- Access the `isFraud` target column (it is removed before `generate_features()` is called)
- Tune model hyperparameters (the LightGBM model is fixed in `eval/evaluate.py`)
- Use internet access or file I/O inside `generate_features()`
- Use non-deterministic operations (no `random` without fixed seed)

**The goal: maximize AUC.** ROC AUC on the held-out validation set (last 20% of transactions by time). Higher is better. The model is fixed — only your features matter.

**Known ceiling**: AUC 0.9459 was achieved by the Kaggle winning solution using 153 engineered features. Key techniques included: UID construction (card1 + addr1 + D1), frequency encodings, temporal D-feature transforms, and aggregation features.

**Simplicity criterion**: All else being equal, simpler is better.

## Useful techniques

These are known to work well on this dataset:
- **UID construction**: Combine card1 + addr1 to create a pseudo client ID, then aggregate features by UID
- **Frequency encoding**: Count-based encoding of categorical variables (card1, addr1, P_emaildomain, etc.)
- **Temporal transforms**: Subtract D1 from TransactionDT-derived day features to get relative time features
- **Interaction features**: Products/ratios of numeric columns (e.g., TransactionAmt / card-level mean)
- **Aggregation features**: Group-by statistics (mean, std, count) over UIDs or categorical groups

## Output format

```
---
auc:              0.9234
n_features:       47
runtime_sec:      12.3
```
