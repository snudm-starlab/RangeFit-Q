#!/bin/bash
# Quantizes LLaVA-v1.3-13B (ScienceQA) with METHOD and evaluates it on the ScienceQA test split.
# Usage: bash scripts/eval_scienceqa.sh METHOD GPU [NUM_CHUNKS CHUNK_IDX] [extra main.py options]
#   METHOD: fp16 | quarot | rangefit
#   With NUM_CHUNKS > 1 the test split is divided into chunks (e.g. one per GPU);
#   merge the results with
#   python src/score_results.py results/METHOD_test.c*.jsonl
#   Extra options are passed to main.py, e.g. --all-weights (results go to METHOD_all_test.c*.jsonl).
set -e
cd "$(dirname "$0")/../src"
METHOD=${1:?method (fp16, quarot or rangefit)}
GPU=${2:-0}
CHUNKS=${3:-1}
IDX=${4:-0}
shift $(( $# < 4 ? $# : 4 ))
TAG=$METHOD
if [[ " $* " == *" --all-weights "* ]]; then
    TAG=${METHOD}_all
fi
OUT=../results/${TAG}_test.c${IDX}.jsonl
CUDA_VISIBLE_DEVICES=$GPU python main.py --method "$METHOD" --data-dir ../data/scienceqa \
    --split test --num-chunks "$CHUNKS" --chunk-idx "$IDX" --out "$OUT" "$@"
