#!/bin/bash
set -e

# Use timeout (Linux) or gtimeout (macOS with coreutils) if available,
# otherwise fall back to running without a timeout wrapper
if command -v timeout &> /dev/null; then
    timeout 300 python eval/evaluate.py
elif command -v gtimeout &> /dev/null; then
    gtimeout 300 python eval/evaluate.py
else
    python eval/evaluate.py
fi
