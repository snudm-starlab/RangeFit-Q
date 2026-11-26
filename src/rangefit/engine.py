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

rangefit/engine.py
    - Greedy decoding engine for LLaVA-LLaMA with a static KV cache and continuous batching

* The KV cache is preallocated for `num_slots` sequences; a finished slot is refilled with the next prompt
  (continuous batching), so long generations do not stall the other sequences.
* The decode step can be captured in CUDA graphs (one graph per KV-length bucket).
* The engine calls the sub-modules of the Hugging Face LlamaDecoderLayer directly, so any linear modules
  inside the layers (e.g. QuantLinear) are used as they are.

Numerics follow the Hugging Face LLaMA implementation (fp16 weights and activations, RoPE tables in fp16),
except that attention uses torch scaled_dot_product_attention.
"""
import math
import time

import torch
import torch.nn.functional as F

from rangefit.prompting import IMAGE_TOKEN_INDEX


def rotate_half(x):
    """Rotates half of the hidden dimension: (x1, x2) -> (-x2, x1) (RoPE helper).

    :param x: tensor (..., head_dim)
    :return: rotated tensor of the same shape
    """
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)
