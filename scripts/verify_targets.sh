#!/bin/bash
# Checks that the merged ScienceQA test results reach the target accuracy (81.5%).
# Usage: bash scripts/verify_targets.sh METHOD   (reads results/METHOD_test.c*.jsonl)
set -e
cd "$(dirname "$0")/../src"
METHOD=${1:-rangefit_q}
python verify_targets.py ../results/${METHOD}_test.c*.jsonl --data-dir ../data/scienceqa
