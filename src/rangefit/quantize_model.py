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

from torch import nn

from rangefit.hadamard import OnlineHadamard
from rangefit.qlinear import QuantLinear
from rangefit.quantizer import ActQuantizer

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


def make_act_quantizer(config):
    """Creates the activation quantizer described by a QuantConfig.

    :param config: QuantConfig
    :return: ActQuantizer
    """
    return ActQuantizer(config.a_bits, config.act_clip, config.act_rms, config.act_midrise)


def wrap_linears(model, config, rotated):
    """Replaces the target nn.Linear modules by QuantLinear (online Hadamard + activation quantizer).

    :param model: LLaVA-LLaMA model (modified in place)
    :param config: QuantConfig
    :param rotated: the rotations have been fused, so the online Hadamards must be applied
    """
    cfg = model.config
    decoder = model.get_model()
    for layer in decoder.layers:
        for name in LAYER_LINEARS:
            pre = None
            if rotated and name == "self_attn.o_proj":
                pre = OnlineHadamard(cfg.hidden_size, "heads", cfg.num_attention_heads)
            if rotated and name == "mlp.down_proj":
                pre = OnlineHadamard(cfg.intermediate_size, "full")
            set_submodule(layer, name, QuantLinear(get_submodule(layer, name), make_act_quantizer(config), pre))
        for group in SHARED_INPUT_GROUPS:
            share = {}
            for name in group:
                get_submodule(layer, name).share = share
    if config.quantize_projector:
        projector = decoder.mm_projector
        if not isinstance(projector, nn.Linear):
            raise NotImplementedError("only the linear projector of LLaVA-v1 is supported")
        pre = OnlineHadamard(projector.in_features, "full") if rotated else None
        decoder.mm_projector = QuantLinear(projector, make_act_quantizer(config), pre)


def quant_linears(model):
    """Lists the QuantLinear modules of the model in a fixed order (layers first, then the projector).

    :param model: LLaVA-LLaMA model
    :return: list of (name, QuantLinear)
    """
    decoder = model.get_model()
    found = []
    for index, layer in enumerate(decoder.layers):
        for name in LAYER_LINEARS:
            module = get_submodule(layer, name)
            if isinstance(module, QuantLinear):
                found.append((f"layers.{index}.{name}", module))
    if isinstance(decoder.mm_projector, QuantLinear):
        found.append(("mm_projector", decoder.mm_projector))
    return found
