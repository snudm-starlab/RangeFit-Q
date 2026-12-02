#!/bin/bash
# Downloads the ScienceQA benchmark (questions, splits, train and test images) into data/scienceqa.
# Usage: bash scripts/download_scienceqa.sh [split ...]   (default: train test; train = scale refit)
set -e
cd "$(dirname "$0")/.."
SPLITS=${@:-train test}
mkdir -p data/scienceqa/images
cd data/scienceqa
BASE=https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa
wget -nc "$BASE/problems.json"
wget -nc "$BASE/pid_splits.json"
cd images
for split in $SPLITS; do
    if [ ! -d "$split" ]; then
        wget -nc "https://scienceqa.s3.us-west-1.amazonaws.com/images/$split.zip"
        unzip -q "$split.zip"
        rm "$split.zip"
    fi
done
echo "ScienceQA ready in data/scienceqa ($SPLITS)"
