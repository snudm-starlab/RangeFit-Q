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

rangefit/compression.py
    - Compression accounting of the W4A4 model: weight memory and bit operations (BOPs)

Weight memory: an INT4 weight takes 4 bits plus one float32 scale per output channel; every other
parameter (embeddings, lm_head, norms, biases, CLIP vision tower) takes 16 bits. Bit operations: a
multiply-accumulate between a b_w-bit weight and a b_a-bit activation costs b_w * b_a bit operations
(256 for fp16 x fp16, 16 for INT4 x INT4).
"""

from torch import nn

from rangefit.qlinear import QuantEmbedding, QuantLinear

FP_BITS = 16
SCALE_BITS = 32


def _quant_bits(module, w_bits=None):
    """Returns (weight bits, activation bits) of a QuantLinear or QuantEmbedding (16 = fp16).

    :param module: QuantLinear or QuantEmbedding
    :param w_bits: weight bits to assume (None = 4 if the layer holds INT4 codes, else 16)
    :return: tuple (weight bits, activation bits)
    """
    if w_bits is None:
        w_bits = (
            4 if (module.weight_codes is not None or module.packed_weight is not None) else FP_BITS
        )
    act = getattr(module, "act_quantizer", None)
    a_bits = act.bits if getattr(act, "enabled", False) else FP_BITS
    return w_bits, a_bits


def _weight_shape(module):
    """Returns (number of weights, number of rows) of a QuantLinear or QuantEmbedding."""
    if isinstance(module, QuantEmbedding):
        return module.num_embeddings * module.embedding_dim, module.num_embeddings
    return module.in_features * module.out_features, module.out_features


def weight_memory(model, w_bits=None):
    """Computes the weight memory of a (possibly quantized) model.

    :param model: model whose quantized layers are QuantLinear modules (may live on the meta device)
    :param w_bits: weight bits assumed for every QuantLinear (None = inferred from the stored codes)
    :return: dict with "params", "quantized_params", "fp16_bytes" (all weights in fp16), "bytes" (as
        quantized), "quantized_layer_fp16_bytes" and "quantized_layer_bytes"
    """
    params = quantized = 0
    quant_bytes = quant_fp16_bytes = other_bytes = 0.0
    seen = set()
    for module in model.modules():
        if isinstance(module, (QuantLinear, QuantEmbedding)):
            layer_w_bits, _ = _quant_bits(module, w_bits)
            count, rows = _weight_shape(module)
            params += count
            layer_bytes = count * layer_w_bits / 8
            if layer_w_bits < FP_BITS:
                quantized += count
                layer_bytes += rows * SCALE_BITS / 8
            quant_bytes += layer_bytes
            quant_fp16_bytes += count * FP_BITS / 8
            if getattr(module, "bias", None) is not None:
                params += module.bias.numel()
                other_bytes += module.bias.numel() * FP_BITS / 8
            seen.update(id(p) for p in module.parameters())
    for param in model.parameters():
        if id(param) not in seen:
            seen.add(id(param))
            params += param.numel()
            other_bytes += param.numel() * FP_BITS / 8
    return {
        "params": params,
        "quantized_params": quantized,
        "fp16_bytes": params * FP_BITS / 8,
        "bytes": quant_bytes + other_bytes,
        "quantized_layer_fp16_bytes": quant_fp16_bytes,
        "quantized_layer_bytes": quant_bytes,
    }


def decode_step_bops(model, context_len, w_bits=None):
    """Counts the bit operations of the LLM for generating one token at a given context length.

    Included: every linear layer of the decoder layers, the lm_head, and the two attention matmuls
    (Q K^T and A V, fp16) of every layer.  The vision tower and the projector run once per image and
    are not part of a decoding step.

    :param model: LLaVA-LLaMA model (quantized layers are QuantLinear modules; may live on the meta
        device)
    :param context_len: number of tokens in the KV cache
    :param w_bits: weight bits assumed for every QuantLinear (None = inferred from the stored codes)
    :return: dict with "fp16_bops", "bops" and "ratio" (= fp16_bops / bops)
    """
    decoder = model.get_model()
    linears = [m for layer in decoder.layers for m in layer.modules() if isinstance(m, nn.Linear)]
    linears += [
        m for layer in decoder.layers for m in layer.modules() if isinstance(m, QuantLinear)
    ]
    linears.append(model.lm_head)
    fp16 = quant = 0.0
    for module in linears:
        macs = module.in_features * module.out_features
        fp16 += macs * FP_BITS * FP_BITS
        if isinstance(module, QuantLinear):
            layer_w_bits, a_bits = _quant_bits(module, w_bits)
            quant += macs * layer_w_bits * a_bits
        else:
            quant += macs * FP_BITS * FP_BITS
    attention = len(decoder.layers) * 2 * context_len * model.config.hidden_size * FP_BITS * FP_BITS
    fp16 += attention
    quant += attention
    return {"fp16_bops": fp16, "bops": quant, "ratio": fp16 / quant}
