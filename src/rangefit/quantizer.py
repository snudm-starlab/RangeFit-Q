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

rangefit/quantizer.py
    - Weight quantizer (symmetric per-output-channel INT4, round-to-nearest with MSE clipping search)
    - Activation quantizers (per-token INT4: max-based range of QuaRot and the RangeFit range)
    - 4-bit packing of the integer weight codes
"""
import torch


def weight_qparams(weight, bits, clip=1.0):
    """Computes the per-row scale of a symmetric uniform weight quantizer.

    :param weight: float tensor of shape (rows, cols)
    :param bits: number of bits
    :param clip: ratio applied to the row maximum (1.0 = no clipping)
    :return: tuple (scale of shape (rows, 1), qmin, qmax)
    """
    qmax = 2 ** (bits - 1) - 1
    amax = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) * clip
    return amax / qmax, -qmax - 1, qmax


def fake_quantize_weight(weight, scale, qmin, qmax):
    """Rounds `weight` to the integer grid defined by `scale` and maps it back to real values.

    :param weight: float tensor of shape (rows, cols)
    :param scale: per-row scale of shape (rows, 1)
    :param qmin: smallest integer code
    :param qmax: largest integer code
    :return: dequantized tensor of the same shape as `weight`
    """
    return torch.clamp(torch.round(weight / scale), qmin, qmax) * scale


def search_weight_scale(weight, bits, grid=100, max_shrink=0.8, norm=2.4):
    """Finds, for every row, the clipping ratio that minimizes the L_p quantization error.

    The candidate ratios are 1, 1 - 1/grid, ..., 1 - (max_shrink * grid - 1)/grid (as the `w_clip`
    option of GPTQ/QuaRot).

    :param weight: float32 tensor of shape (rows, cols)
    :param bits: number of bits
    :param grid: number of ratio steps per unit
    :param max_shrink: largest fraction of the range that may be clipped
    :param norm: exponent p of the error
    :return: tuple (scale of shape (rows, 1), qmin, qmax)
    """
    best_scale, qmin, qmax = weight_qparams(weight, bits, 1.0)
    best_err = torch.full((weight.shape[0], 1), float("inf"), device=weight.device)
    for step in range(int(max_shrink * grid)):
        scale, _, _ = weight_qparams(weight, bits, 1 - step / grid)
        err = (fake_quantize_weight(weight, scale, qmin, qmax) - weight).abs().pow(norm).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
    return best_scale, qmin, qmax


def quantize_weight_rtn(weight, bits=4, mse=True):
    """Symmetric per-output-channel round-to-nearest quantization.

    :param weight: tensor of shape (out_features, in_features)
    :param bits: number of bits
    :param mse: search the clipping ratio that minimizes the error (else use the row maximum)
    :return: tuple (dequantized weight in the dtype of `weight`, dict with integer codes and scales)
    """
    dtype = weight.dtype
    weight = weight.float()
    if mse:
        scale, qmin, qmax = search_weight_scale(weight, bits)
    else:
        scale, qmin, qmax = weight_qparams(weight, bits)
    codes = torch.clamp(torch.round(weight / scale), qmin, qmax)
    dequant = (codes * scale).to(dtype)
    return dequant, {"codes": codes, "scale": scale, "bits": bits}
