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

report_compression.py
    - Prints the weight memory and the bit operations of the FP16 and the W4A4 (RangeFit-Q) LLaVA
      model

Only the configuration files are read; the model is instantiated on the meta device (no weights
loaded).

Example:
    python report_compression.py --model-path liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3
"""

import argparse
import dataclasses

import torch
from transformers import CLIPVisionConfig, CLIPVisionModel

from rangefit.compression import decode_step_bops, weight_memory
from rangefit.llava_model import LlavaConfig, LlavaLlamaForCausalLM
from rangefit.quantize_model import PRESETS, wrap_linears

DEFAULT_MODEL = "liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3"


def build_meta_model(model_path):
    """Instantiates LLaVA (with its CLIP vision tower) on the meta device from the configuration
    files.

    :param model_path: Hugging Face name or local path of the LLaVA checkpoint
    :return: LlavaLlamaForCausalLM on the meta device
    """
    config = LlavaConfig.from_pretrained(model_path)
    vision_config = CLIPVisionConfig.from_pretrained(config.mm_vision_tower)
    with torch.device("meta"):
        model = LlavaLlamaForCausalLM(config)
        holder = (
            torch.nn.Module()
        )  # same attribute layout as rangefit.llava_model.CLIPVisionEncoder
        holder.vision_tower = CLIPVisionModel(vision_config)
        model.get_model().vision_tower = holder
    return model


def compression_report(model, w_bits=4, context_len=512):
    """Computes the compression of a W4A4 model with respect to fp16.

    :param model: model whose linear layers are wrapped into QuantLinear
    :param w_bits: weight bits of the QuantLinear layers
    :param context_len: context length of the decoding step used for the BOPs
    :return: dict with the memory figures (GB), the BOPs figures (GBOPs) and the compression ratios
    """
    memory = weight_memory(model, w_bits=w_bits)
    bops = decode_step_bops(model, context_len, w_bits=w_bits)
    giga = 1e9
    return {
        "params_b": memory["params"] / giga,
        "quantized_params_b": memory["quantized_params"] / giga,
        "fp16_gb": memory["fp16_bytes"] / giga,
        "w4a4_gb": memory["bytes"] / giga,
        "memory_ratio": memory["fp16_bytes"] / memory["bytes"],
        "quantized_layers_ratio": memory["quantized_layer_fp16_bytes"]
        / memory["quantized_layer_bytes"],
        "fp16_gbops": bops["fp16_bops"] / giga,
        "w4a4_gbops": bops["bops"] / giga,
        "bops_ratio": bops["ratio"],
    }


def main():
    """Entry point: prints the compression report."""
    parser = argparse.ArgumentParser(description="Compression report of the W4A4 LLaVA model")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--method", default="rangefit", choices=sorted(PRESETS))
    parser.add_argument(
        "--all-weights", action="store_true", help="INT4 weights for CLIP, embeddings and lm_head"
    )
    parser.add_argument(
        "--context-len", type=int, default=512, help="KV length of the decoding step"
    )
    args = parser.parse_args()
    model = build_meta_model(args.model_path)
    config = dataclasses.replace(PRESETS[args.method], all_weights=args.all_weights)
    wrap_linears(model, config, config.rotate)
    report = compression_report(model, config.w_bits, args.context_len)
    print(
        f"parameters                : {report['params_b']:.3f} B "
        f"({report['quantized_params_b']:.3f} B in INT4 linear layers)"
    )
    print(f"weight memory  FP16       : {report['fp16_gb']:.2f} GB")
    print(
        f"weight memory  W4A4       : {report['w4a4_gb']:.2f} GB  "
        f"-> {report['memory_ratio']:.2f}x smaller (whole model incl. CLIP, embeddings, lm_head)"
    )
    print(f"quantized linear layers   : {report['quantized_layers_ratio']:.2f}x smaller")
    print(
        f"BOPs per decoded token    : FP16 {report['fp16_gbops']:.0f} G, "
        f"W4A4 {report['w4a4_gbops']:.0f} G "
        f"-> {report['bops_ratio']:.2f}x fewer (context {args.context_len})"
    )


if __name__ == "__main__":
    main()
