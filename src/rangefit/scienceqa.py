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
import re

from PIL import Image

from rangefit.prompting import IMAGE_TOKEN, build_chat_prompt, tokenize_with_image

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


def build_samples(problems, ids, tokenizer, image_processor, image_dir, split):
    """Builds model inputs for a list of problems.

    :param problems: dict from `load_problems`
    :param ids: problem ids to build
    :param tokenizer: LLaMA tokenizer
    :param image_processor: CLIP image processor (None for text-only evaluation)
    :param image_dir: directory containing <split>/<problem id>/<image file>
    :param split: split name (sub-directory of `image_dir`)
    :return: list of dicts {id, input_ids, image, prompt}
    """
    samples = []
    for pid in ids:
        problem = problems[pid]
        question = format_question(problem)
        has_image = problem["image"] is not None
        prompt = build_chat_prompt(question, has_image)
        image = None
        if has_image and image_processor is not None:
            with Image.open(os.path.join(image_dir, split, pid, problem["image"])) as raw:
                image = image_processor.preprocess(raw, return_tensors="pt")["pixel_values"][0].half()
        shown = question.replace(IMAGE_TOKEN, "").strip()
        samples.append({"id": pid, "input_ids": tokenize_with_image(prompt, tokenizer), "image": image,
                        "prompt": IMAGE_TOKEN + "\n" + shown if has_image else shown})
    return samples


def extract_answer(text):
    """Parses the predicted option letter from a generated response.

    The LLaVA ScienceQA models end their response with "ANSWER: X."; "The answer is X" and a trailing
    single letter are accepted as fall-backs.  The last match wins.

    :param text: generated response
    :return: option letter ("A" ... "E") or None if no answer can be parsed
    """
    if not text:
        return None
    found = re.findall(r"ANSWER\s*:\s*([A-E])", text, flags=re.IGNORECASE)
    if found:
        return found[-1].upper()
    found = re.findall(r"The\s+answer\s+is\s*([A-E])", text, flags=re.IGNORECASE)
    if found:
        return found[-1].upper()
    letters = "".join(OPTIONS)
    match = re.search(rf"\b([{letters}])\b\s*[\.)]?\s*$", text.strip(), flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None
