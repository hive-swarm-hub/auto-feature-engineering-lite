#!/bin/bash
set -e

echo "=== Auto Feature Engineering Lite: Data Preparation ==="

# Install Python dependencies
echo "Installing dependencies..."
pip install -r requirements.txt --quiet

# Check for kaggle CLI
if ! command -v kaggle &> /dev/null; then
    echo "ERROR: kaggle CLI not found. Install with: pip install kaggle"
    echo "Then configure credentials: https://github.com/Kaggle/kaggle-api#api-credentials"
    exit 1
fi

# Download IEEE-CIS Fraud Detection dataset
DATA_DIR="data"
mkdir -p "$DATA_DIR"

if [ -f "$DATA_DIR/train.parquet" ] && [ -f "$DATA_DIR/val.parquet" ]; then
    echo "Data already prepared. Skipping download."
    exit 0
fi

echo "Downloading IEEE-CIS Fraud Detection dataset from Kaggle..."
kaggle competitions download -c ieee-fraud-detection -p "$DATA_DIR/raw"

echo "Extracting..."
cd "$DATA_DIR/raw"
unzip -o ieee-fraud-detection.zip
cd ../..

echo "Creating temporal train/val split..."
python -c "
import pandas as pd
import os

# Load transaction data
print('Loading transaction data...')
train_transaction = pd.read_csv('data/raw/train_transaction.csv')
train_identity = pd.read_csv('data/raw/train_identity.csv')

# Merge transaction and identity tables
df = train_transaction.merge(train_identity, on='TransactionID', how='left')
print(f'Total rows: {len(df)}, columns: {len(df.columns)}')

# Temporal split: 80% train, 20% validation by TransactionDT
split_point = df['TransactionDT'].quantile(0.8)
train = df[df['TransactionDT'] <= split_point].copy()
val = df[df['TransactionDT'] > split_point].copy()

print(f'Train: {len(train)} rows ({train[\"isFraud\"].mean():.3%} fraud)')
print(f'Val:   {len(val)} rows ({val[\"isFraud\"].mean():.3%} fraud)')

# Save as parquet
train.to_parquet('data/train.parquet', index=False)
val.to_parquet('data/val.parquet', index=False)
print('Saved train.parquet and val.parquet')

# Clean up raw files to save space
import shutil
shutil.rmtree('data/raw')
print('Cleaned up raw files.')
"

echo "=== Data preparation complete ==="
echo "Files: data/train.parquet, data/val.parquet"
