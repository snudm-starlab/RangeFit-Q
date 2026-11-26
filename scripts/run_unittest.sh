#!/bin/bash
# Runs the unit tests of RangeFit-Q (CPU; GPU tests run when CUDA is available).
# Usage: bash scripts/run_unittest.sh
set -e
cd "$(dirname "$0")/../src"
python -m unittest -v unit_test.py
