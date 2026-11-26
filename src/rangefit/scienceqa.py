"""
RangeFit-Q: Distribution-Fitted Activation Ranges for Accurate W4A4 Quantization of Vision-Language Models

Authors:
- Hyunwoo Yang, Seoul National University
- U Kang (ukang@snu.ac.kr), Seoul National University

Version : 1.0.0

Date : Nov. 26th, 2026

Main Contact: Hyunwoo Yang

This software is free of charge under research purposes.

For other purposes (e.g. commercial), please contact the authors.

rangefit/scienceqa.py
    - ScienceQA data: question formatting (QCM format of LLaVA), sample loading, answer parsing, scoring

Expected layout of the official ScienceQA release:
    <data_dir>/problems.json, <data_dir>/pid_splits.json, <image_dir>/<split>/<problem id>/image.png
"""
import json
import os

OPTIONS = ("A", "B", "C", "D", "E")


def format_question(problem):
    """Formats a ScienceQA problem as the LLaVA "QCM" user message.

    "<question>\\nContext: <hint or N/A>\\nOptions: (A) ... (B) ...", followed by "\\n<image>" for problems
    with an image (the same text as LLaVA's convert_sqa_to_llava.py with prompt format QCM-LEPA).

    :param problem: one entry of problems.json
    :return: user message string
    """
    context = " ".join([problem["hint"], ""]).strip() or "N/A"
    choices = " ".join(f"({OPTIONS[i]}) {choice}" for i, choice in enumerate(problem["choices"]))
    text = f"Question: {problem['question']}\nContext: {context}\nOptions: {choices}\n"
    text = text.replace("  ", " ").strip()
    text = text.replace("Question: ", "")
    if problem["image"] is not None:
        text = f"{text}\n<image>"
    return text


def load_problems(data_dir):
    """Loads problems.json of ScienceQA.

    :param data_dir: directory containing problems.json
    :return: dict problem id -> problem
    """
    with open(os.path.join(data_dir, "problems.json"), encoding="utf-8") as file:
        return json.load(file)


def load_split_ids(data_dir, split):
    """Returns the problem ids of one split, in the official order.

    :param data_dir: directory containing pid_splits.json
    :param split: "train", "val" or "test"
    :return: list of problem id strings
    """
    with open(os.path.join(data_dir, "pid_splits.json"), encoding="utf-8") as file:
        return [str(pid) for pid in json.load(file)[split]]


def split_into_chunks(items, num_chunks, chunk_index):
    """Returns the `chunk_index`-th of `num_chunks` contiguous chunks of `items` (the last may be shorter).

    :param items: list to split
    :param num_chunks: number of chunks
    :param chunk_index: index of the returned chunk
    :return: sub-list
    """
    if not 0 <= chunk_index < num_chunks:
        raise ValueError(f"chunk index {chunk_index} out of range for {num_chunks} chunks")
    size = (len(items) + num_chunks - 1) // num_chunks
    return items[chunk_index * size:(chunk_index + 1) * size]
