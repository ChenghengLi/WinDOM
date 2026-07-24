#!/bin/bash
# Seed-variance run #2: GRPO from 4b-hint cp100, seed=2024
# (replicates grpo-4bh with different random seed for error bars)
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
[ -f "$HOME/.env" ] && source "$HOME/.env"
: "${HF_TOKEN:?HF_TOKEN must be set in environment}"
: "${WANDB_API_KEY:?WANDB_API_KEY must be set in environment}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.hf_cache}"
DATA_DIR="$REPO_ROOT/data/win11react_v42_500"   # fetched via scripts/download_dataset.py
CKPT_ROOT="${CKPT_ROOT:-$REPO_ROOT/checkpoints}"
cd "$DATA_DIR"
python3 -m windom train-grpo \
    --model Chengheng/webos-v42-4b-hint \
    --subfolder checkpoint-100 \
    --data-dir "$DATA_DIR" \
    --output-dir "$CKPT_ROOT/v42_grpo_4bh_seed2024" \
    --epochs 1 \
    --batch-size 1 \
    --grad-accum 4 \
    --num-gen 8 \
    --max-comp-len 64 \
    --lr 2e-6 \
    --temperature 1.3 \
    --beta 0.0 \
    --epsilon 0.2 \
    --save-steps 50 \
    --step-offset 0 \
    --seed 2024 \
    --log-every 1 \
    --hf-repo Chengheng/webos-v42-grpo-4bh-seed2024 \
    --wandb \
    --wandb-project webos-gui-grounding \
    --wandb-run-name v42-grpo-4bh-seed2024 \
    --n 5000
echo "TRAINING_DONE"
