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

rangefit/quantize_model.py
    - W4A4 quantization pipeline for LLaVA: rotation, QuantLinear wrapping, INT4 weights, save/load

Quantized: every linear layer of the LLM decoder (q/k/v/o/gate/up/down) and the multimodal projector
(weights INT4 per output channel, activations INT4 per token).  Kept in fp16 by default: the CLIP
vision tower, the token embeddings, the lm_head, the RMSNorms and the KV cache (with
QuantConfig.all_weights the weights of the vision tower, the embeddings and the lm_head are INT4
too).
"""

import gc
import os
from dataclasses import asdict, dataclass

import torch
from torch import nn

from rangefit.hadamard import OnlineHadamard
from rangefit.qlinear import QuantEmbedding, QuantLinear
from rangefit.quantizer import ActQuantizer
from rangefit.rotation import fuse_rmsnorm, random_hadamard_matrix, rotate_model

LAYER_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
VISION_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)
SHARED_INPUT_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("mlp.gate_proj", "mlp.up_proj"),
)


@dataclass
class QuantConfig:
    """Settings of the W4A4 quantization.

    act_clip is the clipping ratio of the max-based range (act_rms False) or the RMS multiplier
    alpha of the RangeFit range (act_rms True).  With all_weights, the CLIP vision tower, the
    token embeddings and the lm_head are also stored with INT4 weights (weight-only quantization,
    their activations stay in fp16), so that every large weight matrix of the model is 4-bit.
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
    all_weights: bool = False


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
    """Replaces the target nn.Linear modules by QuantLinear (online Hadamard + activation
    quantizer).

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
            set_submodule(
                layer,
                name,
                QuantLinear(get_submodule(layer, name), make_act_quantizer(config), pre),
            )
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
    if config.all_weights:
        wrap_remaining_weights(model)


def vision_layers(model):
    """Returns the encoder layers of the CLIP vision tower (empty if no vision tower is attached).

    :param model: LLaVA-LLaMA model
    :return: list of CLIP encoder layers
    """
    tower = model.get_model().vision_tower
    if tower is None:
        return []
    return list(tower.vision_tower.vision_model.encoder.layers)


def wrap_remaining_weights(model):
    """Wraps the lm_head, the token embeddings and the CLIP linears for weight-only INT4 storage.

    :param model: LLaVA-LLaMA model (modified in place)
    """
    decoder = model.get_model()
    model.lm_head = QuantLinear(model.lm_head, ActQuantizer(16))
    decoder.embed_tokens = QuantEmbedding(decoder.embed_tokens)
    for layer in vision_layers(model):
        for name in VISION_LINEARS:
            set_submodule(layer, name, QuantLinear(get_submodule(layer, name), ActQuantizer(16)))


def quant_linears(model):
    """Lists the QuantLinear modules in a fixed order: decoder layers, projector, lm_head, CLIP.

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
    if isinstance(model.lm_head, QuantLinear):
        found.append(("lm_head", model.lm_head))
    for index, layer in enumerate(vision_layers(model)):
        for name in VISION_LINEARS:
            module = get_submodule(layer, name)
            if isinstance(module, QuantLinear):
                found.append((f"vision.layers.{index}.{name}", module))
    return found


def quant_modules(model):
    """Lists every module with INT4 weights: the QuantLinear modules and the QuantEmbedding table.

    :param model: LLaVA-LLaMA model
    :return: list of (name, module)
    """
    found = quant_linears(model)
    if isinstance(model.get_model().embed_tokens, QuantEmbedding):
        found.append(("embed_tokens", model.get_model().embed_tokens))
    return found


def apply_rotation(model, config, device="cuda"):
    """Fuses the RMSNorm gains and the randomized Hadamard rotations into the fp16 weights.

    R1 (hidden x hidden) uses seed rot_seed and R2 (head_dim x head_dim) uses seed rot_seed + 1.

    :param model: LLaVA-LLaMA model (modified in place)
    :param config: QuantConfig
    :param device: device used for the float64 computations
    """
    fuse_rmsnorm(model)
    hidden = model.config.hidden_size
    head_dim = hidden // model.config.num_attention_heads
    rot1 = random_hadamard_matrix(hidden, config.rot_seed, device)
    rot2 = random_hadamard_matrix(head_dim, config.rot_seed + 1, device)
    rotate_model(model, rot1, rot2, rotate_projector_input=config.quantize_projector, device=device)


def quantize_weights(model, config, device="cuda"):
    """Quantizes the weights of every QuantLinear with RTN (INT4 per output channel).

    :param model: LLaVA-LLaMA model after `wrap_linears`
    :param config: QuantConfig
    :param device: device used for the computation
    """
    if config.w_bits >= 16:
        return
    for _, module in quant_modules(model):
        module.quantize_weight(config.w_bits, device, config.weight_mse)


def save_quantized(model, config, path, norms=None):
    """Saves the packed INT4 weight codes of all quantized modules (and the config) to `path`.

    The other weights (norms, vision embeddings, biases) are not saved: they are recomputed from the
    original checkpoint by the (deterministic) rotation when the file is loaded.  Modules that are
    already packed (e.g. after a scale refit) are saved from their packed buffers.

    :param model: quantized model
    :param config: QuantConfig used for the quantization
    :param path: output file
    :param norms: optional dict of refitted RMSNorm gains (see `scale_refit.refitted_norms`)
    """
    state = {"config": asdict(config), "linears": {}}
    for name, module in quant_modules(model):
        if module.weight_codes is not None:
            state["linears"][name] = module.weight_codes
        elif module.packed_weight is not None:
            state["linears"][name] = {
                "packed": module.packed_weight.detach().cpu(),
                "scale": module.weight_scale.detach().float().cpu().reshape(-1, 1),
            }
        else:
            raise RuntimeError(f"{name} has no INT4 weight codes")
    if norms is not None:
        state["norms"] = norms
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_quantized(model, path):
    """Loads INT4 weight codes saved by `save_quantized` into a wrapped (and rotated) model.

    Refitted RMSNorm gains stored in the file replace the gains of the rotated model.

    :param model: model after `apply_rotation` and `wrap_linears` with the same config
    :param path: file written by `save_quantized`
    :return: the QuantConfig stored in the file
    """
    state = torch.load(path, map_location="cpu")
    for name, module in quant_modules(model):
        module.load_weight_codes(state["linears"][name])
    decoder = model.get_model()
    for name, gain in state.get("norms", {}).items():
        norm = decoder.norm if name == "norm" else get_submodule(decoder, name)
        norm.weight.data = gain.to(norm.weight.device, norm.weight.dtype)
    return QuantConfig(**state["config"])


def pack_weights(model, device="cuda"):
    """Switches every QuantLinear to packed 4-bit weight storage on `device`.

    :param model: quantized model
    :param device: device of the packed codes
    :return: number of packed layers
    """
    count = 0
    for _, module in quant_modules(model):
        if module.weight_codes is not None:
            module.to_packed(device)
            count += 1
    gc.collect()
    return count


def quantize_llava(model, config, device="cuda", load_path=None, save_path=None):
    """Runs the whole W4A4 pipeline on a freshly loaded fp16 LLaVA model.

    1. fuse the RMSNorm gains and the randomized Hadamard rotations (if config.rotate),
    2. wrap the linear layers into QuantLinear with online Hadamards and activation quantizers,
    3. quantize the weights with RTN (or load INT4 codes saved earlier).

    :param model: LLaVA-LLaMA model loaded with `load_llava` (modified in place)
    :param config: QuantConfig
    :param device: device used for the offline computations
    :param load_path: optional file of `save_quantized` to load instead of quantizing
    :param save_path: optional file to save the INT4 codes to
    :return: the model
    """
    if config.rotate:
        apply_rotation(model, config, device)
    wrap_linears(model, config, config.rotate)
    if load_path:
        load_quantized(model, load_path)
    else:
        quantize_weights(model, config, device)
    if save_path:
        save_quantized(model, config, save_path)
    return model
