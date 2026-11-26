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

verify_targets.py
    - Checks the ScienceQA accuracy of generated responses against the target accuracy

Example:
    python verify_targets.py ../results/rangefit_test.c0.jsonl ../results/rangefit_test.c1.jsonl
"""

import argparse

from rangefit import scienceqa
from score_results import merge_records

TARGET_ACCURACY = 81.5
NUM_TEST_QUESTIONS = 4241


def check_accuracy(result, target=TARGET_ACCURACY, expected_questions=NUM_TEST_QUESTIONS):
    """Compares a ScienceQA score with the target accuracy.

    :param result: dict from `rangefit.scienceqa.score_predictions`
    :param target: target accuracy (%)
    :param expected_questions: number of questions the evaluation must cover (0 = any)
    :return: tuple (passed, list of message strings)
    """
    messages = []
    passed = True
    if expected_questions and result["n"] != expected_questions:
        passed = False
        messages.append(f"FAIL: {result['n']} questions answered, {expected_questions} expected")
    status = "PASS" if result["ALL"] >= target else "FAIL"
    passed = passed and status == "PASS"
    messages.append(
        f"{status}: accuracy {result['ALL']:.2f}% (target {target:.2f}%, "
        f"{result['correct']}/{result['n']} correct)"
    )
    return passed, messages


def main():
    """Entry point: prints PASS/FAIL and exits with status 1 if a target is missed."""
    parser = argparse.ArgumentParser(description="Verify the ScienceQA target accuracy")
    parser.add_argument("files", nargs="+", help="jsonl files written by main.py")
    parser.add_argument(
        "--data-dir", default="../data/scienceqa", help="directory with problems.json"
    )
    parser.add_argument(
        "--target", type=float, default=TARGET_ACCURACY, help="target accuracy (%%)"
    )
    parser.add_argument(
        "--expect",
        type=int,
        default=NUM_TEST_QUESTIONS,
        help="number of questions of the evaluated split (0 = do not check)",
    )
    args = parser.parse_args()
    problems = scienceqa.load_problems(args.data_dir)
    result = scienceqa.score_predictions(merge_records(args.files), problems)
    print(scienceqa.format_scores(result))
    passed, messages = check_accuracy(result, args.target, args.expect)
    for message in messages:
        print(message)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
