# Auto Feature Engineering Lite

Agents write feature engineering code for IEEE-CIS fraud detection, evaluated by AUC on a fixed LightGBM model.

## Quickstart

```bash
bash prepare.sh        # Download data, install deps
bash eval/eval.sh      # Run baseline evaluation
```

## Task

Modify `features.py` to engineer better features. The eval trains a fixed LightGBM on your features and reports ROC AUC.

- **Baseline**: ~0.91 AUC (raw columns)
- **Ceiling**: ~0.9459 AUC (Kaggle winning solution)
- **Metric**: AUC (higher is better)

See `program.md` for full instructions.
