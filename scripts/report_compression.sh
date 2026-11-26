#!/bin/bash
# Prints the weight memory and the bit operations of FP16 and W4A4 (RangeFit-Q) LLaVA-v1.3-13B.
# Usage: bash scripts/report_compression.sh
set -e
cd "$(dirname "$0")/../src"
python report_compression.py --model-path liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3
