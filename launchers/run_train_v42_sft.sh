#!/bin/bash
# Plain SFT baseline on the WinDOM (v4.2-500) dataset, official prompt.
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
python3 -m windom train-sft \
    --model Qwen/Qwen3.5-2B \
    --data-dir gemma4_ready \
    --output-dir "$CKPT_ROOT/v42_sft" \
    --epochs 1 \
    --batch_size 2 \
    --grad_accum 16 \
    --lr 5e-6 \
    --official-prompt \
    --save-steps 100 \
    --log-every 1 \
    --hf-repo Chengheng/webos-v42-sft \
    --wandb \
    --wandb-project webos-gui-grounding \
    --wandb-run-name v42-sft
echo "TRAINING_DONE"
