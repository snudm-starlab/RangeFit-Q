"""
RangeFit-Q: Distribution-Fitted Activation Ranges for Accurate W4A4 Quantization of VLMs

Authors:
- Hyunwoo Yang, Seoul National University
- U Kang (ukang@snu.ac.kr), Seoul National University

Version : 1.0.0

Date : Nov. 26th, 2026

Main Contact: Hyunwoo Yang

This software is free of charge under research purposes.

For other purposes (e.g. commercial), please contact the authors.

score_results.py
    - Merges generated ScienceQA responses (e.g. the chunks of one run) and prints the accuracy

Example:
    python score_results.py ../results/rangefit_test.c0.jsonl ../results/rangefit_test.c1.jsonl
"""

import argparse
import json

from rangefit import scienceqa


def merge_records(paths):
    """Reads jsonl files of responses (a later answer to a question replaces an earlier one).

    :param paths: list of jsonl paths
    :return: list of records, one per question
    """
    merged = {}
    for path in paths:
        with open(path, encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    merged[str(record["question_id"])] = record
    return list(merged.values())


def main():
    """Entry point: prints the ScienceQA accuracy of the merged responses."""
    parser = argparse.ArgumentParser(description="Score ScienceQA responses")
    parser.add_argument("files", nargs="+", help="jsonl files written by main.py")
    parser.add_argument(
        "--data-dir", default="../data/scienceqa", help="directory with problems.json"
    )
    parser.add_argument("--expect", type=int, default=0, help="warn if fewer questions are found")
    args = parser.parse_args()
    records = merge_records(args.files)
    if args.expect and len(records) < args.expect:
        print(f"[warning] only {len(records)} of {args.expect} questions answered")
    result = scienceqa.score_predictions(records, scienceqa.load_problems(args.data_dir))
    print(scienceqa.format_scores(result))


if __name__ == "__main__":
    main()
