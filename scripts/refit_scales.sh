#!/bin/bash
# RangeFit-Q: quantizes every weight of LLaVA-v1.3-13B to INT4 (W4A4 for the LLM and the projector,
# W4 for CLIP, the embeddings and the lm_head) and refits the INT4 weight scales to the FP16 output
# distribution on 256 ScienceQA training answers (about 10 minutes on one A100).
# Usage: bash scripts/refit_scales.sh GPU   (writes checkpoints/rangefit_q.pt)
set -e
cd "$(dirname "$0")/../src"
GPU=${1:-0}
mkdir -p ../checkpoints
CUDA_VISIBLE_DEVICES=$GPU python refit.py --all-weights --data-dir ../data/scienceqa \
    --out ../checkpoints/rangefit_q.pt
