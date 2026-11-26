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

rangefit/prompting.py
    - LLaVA-v1 conversation prompt and tokenization with the image placeholder token
"""
import torch

IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_INDEX = -200
SYSTEM_PROMPT = ("A chat between a curious human and an artificial intelligence assistant. "
                 "The assistant gives helpful, detailed, and polite answers to the human's questions.")


def build_chat_prompt(question, has_image):
    """Builds the single-turn llava_v1 prompt "<system> USER: <question> ASSISTANT:".

    :param question: user message (an "<image>" placeholder inside it is removed)
    :param has_image: put the image placeholder in front of the question
    :return: prompt string
    """
    message = question.replace(IMAGE_TOKEN, "").strip()
    if has_image:
        message = IMAGE_TOKEN + "\n" + message
    return f"{SYSTEM_PROMPT} USER: {message} ASSISTANT:"


def tokenize_with_image(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX):
    """Tokenizes a prompt and replaces every "<image>" placeholder by `image_token_index`.

    Each text chunk is tokenized separately; the BOS token is kept only once at the start and every
    placeholder becomes a single `image_token_index` entry (as in the original LLaVA implementation).

    :param prompt: prompt string
    :param tokenizer: LLaMA tokenizer
    :param image_token_index: id inserted for the image placeholder
    :return: 1-D LongTensor of token ids
    """
    chunks = [tokenizer(chunk).input_ids for chunk in prompt.split(IMAGE_TOKEN)]
    input_ids = []
    offset = 0
    if chunks and chunks[0] and chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(chunks[0][0])
    for index, chunk in enumerate(chunks):
        if index > 0:
            input_ids.append(image_token_index)
        input_ids.extend(chunk[offset:])
    return torch.tensor(input_ids, dtype=torch.long)
