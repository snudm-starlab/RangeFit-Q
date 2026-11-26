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

rangefit/quantizer.py
    - Weight quantizer (symmetric per-output-channel INT4, round-to-nearest with MSE clipping
      search)
    - Activation quantizers (per-token INT4: max-based range of QuaRot and the RangeFit range)
    - 4-bit packing of the integer weight codes
"""

import functools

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
        err = (
            (fake_quantize_weight(weight, scale, qmin, qmax) - weight)
            .abs()
            .pow(norm)
            .sum(dim=1, keepdim=True)
        )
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


def pack_int4(codes):
    """Packs signed 4-bit integer codes two per byte (low nibble = even column).

    :param codes: tensor of shape (rows, cols) with integer values in [-8, 7] and an even number of
        columns
    :return: uint8 tensor of shape (rows, cols // 2)
    """
    rows, cols = codes.shape
    if cols % 2:
        raise ValueError("pack_int4 needs an even number of columns")
    unsigned = (codes + 8).to(torch.uint8)
    if int(unsigned.max()) > 15:
        raise ValueError("codes must lie in [-8, 7]")
    return (unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)).contiguous().view(rows, cols // 2)


def unpack_int4(packed, scale, dtype=torch.float16):
    """Dequantizes packed 4-bit codes: W = (code) * scale, computed in float32.

    :param packed: uint8 tensor of shape (rows, cols // 2) produced by `pack_int4`
    :param scale: per-row scale of shape (rows, 1)
    :param dtype: dtype of the returned tensor
    :return: dequantized tensor of shape (rows, cols)
    """
    rows = packed.shape[0]
    unsigned = torch.stack([packed & 0xF, packed >> 4], dim=2).reshape(rows, -1).float()
    return ((unsigned - 8) * scale.to(packed.device).float().reshape(rows, 1)).to(dtype)


def token_range(x, clip, use_rms):
    """Computes the per-token quantization range a_t of a float32 activation tensor.

    max-based (QuaRot):  a_t = clip * max_k |x_tk|
    RangeFit:            a_t = min(clip * RMS(x_t), max_k |x_tk|)

    After the Hadamard rotation the entries of a token are close to a zero-mean Gaussian, so
    RMS(x_t) is an efficient estimate of its standard deviation, while the maximum of n Gaussian
    samples grows like sqrt(2 ln n) standard deviations and wastes most of the 4-bit grid on values
    that almost never occur.

    :param x: float32 tensor (..., channels)
    :param clip: clipping ratio (max-based) or the multiplier alpha of the RMS (RangeFit)
    :param use_rms: use the RangeFit range instead of the max-based range
    :return: tensor (..., 1) with the range of every token
    """
    amax = x.abs().amax(dim=-1, keepdim=True)
    if not use_rms:
        return amax * clip
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
    return torch.minimum(rms * clip, amax)


def fake_quantize_activation(x, bits=4, clip=1.0, use_rms=False, midrise=False):
    """Per-token symmetric fake quantization (reference PyTorch implementation).

    The default grid has the integer levels {-2^(b-1), ..., 2^(b-1) - 1} * s with s = a_t / (2^(b-1)
    - 1). The midrise grid uses the 2^b half-integer levels {-2^(b-1) + 1/2, ..., 2^(b-1) - 1/2} * s
    with s = a_t / (2^(b-1) - 1/2): all 16 levels are used symmetrically and the outermost level
    equals a_t.

    :param x: activation tensor (..., channels)
    :param bits: number of bits
    :param clip: clipping ratio (max-based) or RMS multiplier alpha (RangeFit)
    :param use_rms: RangeFit range min(alpha * RMS, max) instead of clip * max
    :param midrise: use the midrise grid
    :return: dequantized tensor with the shape and dtype of x
    """
    xf = x.float()
    qmax = 2 ** (bits - 1) - 1
    amax = token_range(xf, clip, use_rms)
    if midrise:
        scale = (amax / (qmax + 0.5)).clamp(min=1e-8)
        codes = torch.clamp(torch.floor(xf / scale), -qmax - 1, qmax)
        out = (codes + 0.5) * scale
    else:
        scale = (amax / qmax).clamp(min=1e-8)
        codes = torch.clamp(torch.round(xf / scale), -qmax - 1, qmax)
        out = codes * scale
    return out.to(x.dtype)


@functools.lru_cache(maxsize=None)
def _triton_available():
    """Returns True if the Triton kernels can be imported."""
    try:
        import rangefit.triton_kernels  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        return False
    return True


class ActQuantizer(torch.nn.Module):
    """Per-token dynamic activation quantizer.

    The range of every token is computed at run time from the token itself, so the quantized
    activations can be fed to an integer GEMM with one scale per token (and one scale per output
    channel of the weight). CUDA inputs use a fused Triton kernel; other inputs use the reference
    PyTorch implementation.
    """

    use_triton = True

    def __init__(self, bits=4, clip=1.0, use_rms=False, midrise=False):
        """Creates the quantizer.

        :param bits: number of bits (16 or more disables quantization)
        :param clip: clipping ratio (max-based) or RMS multiplier alpha (RangeFit)
        :param use_rms: RangeFit range min(alpha * RMS, max) instead of clip * max
        :param midrise: use the 16-level midrise grid
        """
        super().__init__()
        self.bits = bits
        self.clip = clip
        self.use_rms = use_rms
        self.midrise = midrise
        self.enabled = bits < 16

    def forward(self, x):
        """Fake-quantizes x token by token.

        :param x: activation tensor (..., channels)
        :return: dequantized tensor with the shape and dtype of x
        """
        if not self.enabled:
            return x
        if x.is_cuda and ActQuantizer.use_triton and _triton_available():
            from rangefit.triton_kernels import (
                fake_quantize_activation_triton,
            )  # pylint: disable=import-outside-toplevel

            return fake_quantize_activation_triton(
                x, self.bits, self.clip, self.use_rms, self.midrise
            )
        return fake_quantize_activation(x, self.bits, self.clip, self.use_rms, self.midrise)

    def extra_repr(self):
        """Returns the module description used by print(module)."""
        return f"bits={self.bits}, clip={self.clip}, rms={self.use_rms}, midrise={self.midrise}"
