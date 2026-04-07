"""
Evaluation script for auto-feature-engineering-lite.
DO NOT MODIFY — this is the fixed evaluation harness.

Loads IEEE-CIS data, imports the agent's features.py, trains a fixed LightGBM,
and reports ROC AUC on the held-out validation set.
"""

import time
import signal
import sys
import importlib.util
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

# --- Fixed LightGBM hyperparameters (DO NOT CHANGE) ---
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

FEATURE_TIMEOUT = 60  # seconds


def timeout_handler(signum, frame):
    raise TimeoutError("generate_features() exceeded 60 second time limit")


def load_features_module():
    """Import the agent's features.py from the repo root."""
    spec = importlib.util.spec_from_file_location("features", "features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_feature_generation(generate_features, df):
    """Run generate_features with a timeout."""
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(FEATURE_TIMEOUT)
    try:
        result = generate_features(df)
    finally:
        signal.alarm(0)
    return result


def main():
    # Load data
    print("Loading data...")
    df_train = pd.read_parquet("data/train.parquet")
    df_val = pd.read_parquet("data/val.parquet")

    # Separate target
    y_train = df_train["isFraud"].values
    y_val = df_val["isFraud"].values

    # Drop target before passing to generate_features (prevents leakage)
    df_train_features = df_train.drop(columns=["isFraud"])
    df_val_features = df_val.drop(columns=["isFraud"])

    # Load and run agent's feature generation
    print("Generating features...")
    try:
        features_module = load_features_module()
        t0 = time.time()
        df_train_transformed = run_feature_generation(
            features_module.generate_features, df_train_features
        )
        df_val_transformed = run_feature_generation(
            features_module.generate_features, df_val_features
        )
        runtime_sec = time.time() - t0
    except Exception as e:
        print(f"Feature generation failed: {e}", file=sys.stderr)
        print("---")
        print("auc:              0.0000")
        print("n_features:       0")
        print("runtime_sec:      0.0")
        sys.exit(0)

    # Select only numeric columns for LightGBM
    numeric_cols = df_train_transformed.select_dtypes(include=[np.number]).columns.tolist()
    n_features = len(numeric_cols)

    if n_features == 0:
        print("No numeric features produced.", file=sys.stderr)
        print("---")
        print("auc:              0.0000")
        print("n_features:       0")
        print(f"runtime_sec:      {runtime_sec:.1f}")
        sys.exit(0)

    X_train = df_train_transformed[numeric_cols].values
    X_val = df_val_transformed[numeric_cols].values

    # Replace inf/nan
    X_train = np.nan_to_num(X_train, nan=-999, posinf=999999, neginf=-999999)
    X_val = np.nan_to_num(X_val, nan=-999, posinf=999999, neginf=-999999)

    # Train fixed LightGBM
    print(f"Training LightGBM on {n_features} features...")
    import lightgbm as lgb

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.log_evaluation(period=0)],
    )

    # Predict and score
    y_pred = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, y_pred)

    # Print results in hive format
    print("---")
    print(f"auc:              {auc:.4f}")
    print(f"n_features:       {n_features}")
    print(f"runtime_sec:      {runtime_sec:.1f}")


if __name__ == "__main__":
    main()
