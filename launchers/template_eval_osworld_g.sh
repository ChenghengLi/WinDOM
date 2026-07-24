#!/bin/bash
# Template: OSWorld-G eval (MMInstruction/OSWorld-G from HF, point-in-bbox accuracy).
# Copy this file, set CHECKPOINT/SUBFOLDER/TAG, and run.
# Example (paper GRPO on SFD-4B cp900 init, step 100):
#   Chengheng/webos-v42-grpo-4bhint-cp900 checkpoint-100
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
[ -f "$HOME/.env" ] && source "$HOME/.env"
: "${HF_TOKEN:?HF_TOKEN must be set}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.hf_cache}"
export TORCHDYNAMO_DISABLE=1

CHECKPOINT="${CHECKPOINT:-Chengheng/webos-v42-grpo-4bhint-cp900}"   # HF repo or local path
SUBFOLDER="${SUBFOLDER:-checkpoint-100}"                          # "" for repo root / local path
TAG="${TAG:-osworld_g_grpo_4bhint_cp100}"

OUT_DIR="$REPO_ROOT/eval_results/${TAG}"
mkdir -p "$OUT_DIR"
python3 -m windom eval-osworld-g \
    --checkpoint "$CHECKPOINT" --subfolder "$SUBFOLDER" \
    --out "$OUT_DIR/results.jsonl" \
    2>&1 | tee "$OUT_DIR/eval.log"
echo "EVAL_DONE"
