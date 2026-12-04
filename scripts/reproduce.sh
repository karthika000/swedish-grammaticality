#!/usr/bin/env bash
# Rebuild the dataset and retrain the model from scratch, then evaluate on the starter test set.
# Takes about 30-40 minutes on a single T4 / ~15 minutes on an A100.
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -r requirements-train.txt
python scripts/build_dataset.py --n-wiki 5000 --out data/built --workers 2 --seed 13
python scripts/train.py --data data/built --out models/scorer --epochs 1 --seed 13
GRAMMAR_SCORER_MODEL=models/scorer python evaluate.py
