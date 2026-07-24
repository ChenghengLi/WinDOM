#!/bin/bash
# Template: held-out WinDOM test-set eval (point-in-bbox accuracy, greedy decoding).
# Copy this file, set CHECKPOINT/SUBFOLDER/TAG, and run.
# Example (paper's champion): Chengheng/webos-v42-grpo-4bhint-cp900 checkpoint-550
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
[ -f "$HOME/.env" ] && source "$HOME/.env"
: "${HF_TOKEN:?HF_TOKEN must be set}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.hf_cache}"
export TORCHDYNAMO_DISABLE=1

CHECKPOINT="${CHECKPOINT:-Chengheng/webos-v42-grpo-4bhint-cp900}"   # HF repo or local path
SUBFOLDER="${SUBFOLDER:-checkpoint-550}"                          # "" for repo root / local path
TAG="${TAG:-grpo_4bhint_cp550}"

DATA_DIR="$REPO_ROOT/data/win11react_v42_500"    # fetched via scripts/download_dataset.py
OUT_DIR="$REPO_ROOT/eval_results/own_${TAG}"
mkdir -p "$OUT_DIR"
cd "$DATA_DIR"
python3 -m windom eval-own \
    --checkpoint "$CHECKPOINT" --subfolder "$SUBFOLDER" \
    --data-path "$DATA_DIR/gemma4_ready/test.jsonl" \
    --n 2000 --batch-size 4 --official-prompt \
    --out "$OUT_DIR/results.jsonl" \
    2>&1 | tee "$OUT_DIR/eval.log"
echo "EVAL_DONE"
