#!/bin/sh
# Keep XGBoost and PyTorch in separate processes on macOS.
set -eu
cd "$(dirname "$0")/.."
directory=results/unsw_final
for model in xgb mlp ft; do
    .venv/bin/python -u scripts/tune_unsw.py --model "$model" --out "$directory"
done
for model in xgb mlp ft; do
    .venv/bin/python -u scripts/unsw_sweep.py --model "$model" --device mps --tuning "$directory" --wandb
done
.venv/bin/python scripts/unsw_sweep.py --summary --tuning "$directory" --wandb
