#!/bin/bash
# Template: ScreenSpot-V2 / ScreenSpot-Pro eval (official prompt, greedy decoding).
# Benchmarks are prepared by scripts/download_eval_benchmarks.py into
# $REPO_ROOT/eval_benchmarks/{screenspot_v2,screenspot_pro}/samples.json.
# Copy this file, set CHECKPOINT/SUBFOLDER/BENCHMARK/TAG, and run.
# Example (paper SFD-4B cp200 on SS-V2): Chengheng/webos-v42-4b-hint checkpoint-200 screenspot_v2
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
[ -f "$HOME/.env" ] && source "$HOME/.env"
: "${HF_TOKEN:?HF_TOKEN must be set}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.hf_cache}"
export TORCHDYNAMO_DISABLE=1

CHECKPOINT="${CHECKPOINT:-Chengheng/webos-v42-4b-hint}"   # HF repo or local path
SUBFOLDER="${SUBFOLDER:-checkpoint-200}"                  # "" for repo root / local path
BENCHMARK="${BENCHMARK:-screenspot_v2}"                   # screenspot_v2 | screenspot_pro
TAG="${TAG:-4bhint_cp200_ssv2}"

OUT_DIR="$REPO_ROOT/eval_results/${TAG}"
mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"
python3 -m windom eval-screenspot \
    --checkpoint "$CHECKPOINT" --subfolder "$SUBFOLDER" \
    --samples-json "$REPO_ROOT/eval_benchmarks/${BENCHMARK}/samples.json" \
    --official-prompt \
    --out "$OUT_DIR/results.jsonl" \
    2>&1 | tee "$OUT_DIR/eval.log"
echo "EVAL_DONE"
