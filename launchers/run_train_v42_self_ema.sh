#!/bin/bash
# Self-EMA distillation on WinDOM (v4.2-500), official prompt.
# NOTE: the original launcher called 16d_train_self_ema.py (v1, formerly under
# scripts/), which was never committed to the source repo and is lost.
# src/windom/training/sfd_self_ema.py is the successor (v2); it is a superset and runs the
# same recipe with these flags.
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
python3 -m windom train-sfd-ema \
    --model Qwen/Qwen3.5-2B \
    --teacher-model Qwen/Qwen3.5-2B \
    --data-dir gemma4_ready \
    --output-dir "$CKPT_ROOT/v42_self_ema" \
    --epochs 1 \
    --batch_size 2 \
    --grad_accum 16 \
    --lr 5e-6 \
    --kl-type reverse \
    --kl-temperature 1.0 \
    --ema-alpha 0.01 \
    --on-policy-max-new-tokens 40 \
    --teacher-mode hint \
    --official-prompt \
    --save-steps 100 \
    --log-every 1 \
    --hf-repo Chengheng/webos-v42-self-ema \
    --wandb \
    --wandb-project webos-gui-grounding \
    --wandb-run-name v42-self-ema
echo "TRAINING_DONE"
