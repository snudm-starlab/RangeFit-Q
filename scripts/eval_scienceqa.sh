#!/bin/bash
# Quantizes LLaVA-v1.3-13B (ScienceQA) with METHOD and evaluates it on the ScienceQA test split.
# Usage: bash scripts/eval_scienceqa.sh METHOD GPU [NUM_CHUNKS CHUNK_IDX]
#   METHOD: fp16 | quarot | rangefit
#   With NUM_CHUNKS > 1 the test split is divided into chunks (e.g. one per GPU);
#   merge the results with
#   python src/score_results.py results/METHOD_test.c*.jsonl
set -e
cd "$(dirname "$0")/../src"
METHOD=${1:?method (fp16, quarot or rangefit)}
GPU=${2:-0}
CHUNKS=${3:-1}
IDX=${4:-0}
OUT=../results/${METHOD}_test.c${IDX}.jsonl
CUDA_VISIBLE_DEVICES=$GPU python main.py --method "$METHOD" --data-dir ../data/scienceqa \
    --split test --num-chunks "$CHUNKS" --chunk-idx "$IDX" --out "$OUT"
