#!/bin/bash
# GRPO training starting from webos-v42-self-ema/checkpoint-900
# (converged self-EMA init — saturation-depth ablation arm).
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
    --model Chengheng/webos-v42-self-ema \
    --subfolder checkpoint-900 \
    --data-dir "$DATA_DIR" \
    --output-dir "$CKPT_ROOT/v42_grpo_ema_cp900" \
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
    --log-every 1 \
    --hf-repo Chengheng/webos-v42-grpo-ema \
    --wandb \
    --wandb-project webos-gui-grounding \
    --wandb-run-name v42-grpo-ema-cp900 \
    --n 8000
echo "TRAINING_DONE"
