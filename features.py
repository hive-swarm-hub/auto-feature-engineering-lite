import pandas as pd
import numpy as np


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes raw IEEE-CIS transaction data.
    Returns the same DataFrame with new feature columns added.

    The model is a fixed LightGBM -- you can only control which features exist.
    The target column 'isFraud' will be separated before training.

    Constraints:
    - No internet access, no file I/O
    - Must complete in <60 seconds on the full dataset
    - Allowed imports: numpy, pandas, scipy, sklearn.preprocessing
    - Must be deterministic (same input = same output)
    """
    # Baseline: return raw columns unchanged
    return df
