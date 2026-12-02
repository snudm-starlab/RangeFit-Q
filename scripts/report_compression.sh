#!/bin/bash
# Prints the weight memory and the bit operations of FP16 and RangeFit-Q (every weight in INT4,
# W4A4 linear layers) LLaVA-v1.3-13B.
# Usage: bash scripts/report_compression.sh
set -e
cd "$(dirname "$0")/../src"
python report_compression.py --model-path liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3 --all-weights
