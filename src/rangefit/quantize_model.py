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

rangefit/quantize_model.py
    - W4A4 quantization pipeline for LLaVA: rotation, QuantLinear wrapping, INT4 weights, save/load

Quantized: every linear layer of the LLM decoder (q/k/v/o/gate/up/down) and the multimodal projector
(weights INT4 per output channel, activations INT4 per token).  Kept in fp16: the CLIP vision tower,
the token embeddings, the lm_head, the RMSNorms and the KV cache.
"""
from dataclasses import dataclass

LAYER_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
SHARED_INPUT_GROUPS = (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                       ("mlp.gate_proj", "mlp.up_proj"))


@dataclass
class QuantConfig:
    """Settings of the W4A4 quantization.

    act_clip is the clipping ratio of the max-based range (act_rms False) or the RMS multiplier alpha of
    the RangeFit range (act_rms True).
    """

    w_bits: int = 4
    a_bits: int = 4
    act_clip: float = 2.6
    act_rms: bool = True
    act_midrise: bool = True
    weight_mse: bool = True
    rotate: bool = True
    rot_seed: int = 0
    quantize_projector: bool = True


PRESETS = {
    "quarot": QuantConfig(act_clip=0.9, act_rms=False, act_midrise=False),
    "rangefit": QuantConfig(act_clip=2.6, act_rms=True, act_midrise=True),
}


def get_submodule(module, name):
    """Returns the sub-module at a dotted path (e.g. "self_attn.q_proj").

    :param module: root module
    :param name: dotted attribute path
    :return: the sub-module
    """
    for part in name.split("."):
        module = getattr(module, part)
    return module


def set_submodule(module, name, new):
    """Replaces the sub-module at a dotted path.

    :param module: root module
    :param name: dotted attribute path
    :param new: replacement module
    """
    parts = name.split(".")
    for part in parts[:-1]:
        module = getattr(module, part)
    setattr(module, parts[-1], new)
