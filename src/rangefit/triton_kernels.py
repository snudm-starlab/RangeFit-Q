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

rangefit/triton_kernels.py
    - Fused Triton kernels: per-token activation fake quantization and 4-bit weight dequantization
"""

# Triton kernels follow Triton's naming conventions (upper-case pointer and constexpr arguments).
# pylint: disable=invalid-name,too-many-arguments,too-many-positional-arguments,too-many-locals
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _fake_quant_row_kernel(
    X,
    Y,
    N,
    stride_x,
    stride_y,
    qmax,
    clip,
    RMS: tl.constexpr,
    MIDRISE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per token row: computes the token range, quantizes and dequantizes the row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    if RMS:
        rms = tl.sqrt(tl.sum(x * x, axis=0) / N)
        amax = tl.minimum(rms * clip, tl.max(tl.abs(x), axis=0))
    else:
        amax = tl.max(tl.abs(x), axis=0) * clip
    if MIDRISE:
        scale = tl.maximum(amax / (qmax + 0.5), 1e-8)
        q = tl.floor(x / scale)
        q = tl.minimum(tl.maximum(q, -qmax - 1.0), qmax)
        y = (q + 0.5) * scale
    else:
        scale = tl.maximum(amax / qmax, 1e-8)
        q = libdevice.rint(x / scale)
        q = tl.minimum(tl.maximum(q, -qmax - 1.0), qmax)
        y = q * scale
    tl.store(Y + row * stride_y + offs, y.to(Y.dtype.element_ty), mask=mask)


def fake_quantize_activation_triton(x, bits=4, clip=1.0, use_rms=False, midrise=False):
    """Triton version of `rangefit.quantizer.fake_quantize_activation` (CUDA tensors only).

    :param x: CUDA activation tensor (..., channels)
    :param bits: number of bits
    :param clip: clipping ratio (max-based) or RMS multiplier alpha (RangeFit)
    :param use_rms: RangeFit range min(alpha * RMS, max) instead of clip * max
    :param midrise: use the midrise grid
    :return: dequantized tensor with the shape and dtype of x
    """
    shape = x.shape
    channels = shape[-1]
    rows = x.reshape(-1, channels)
    if not rows.is_contiguous():
        rows = rows.contiguous()
    out = torch.empty_like(rows)
    block = triton.next_power_of_2(channels)
    num_warps = 4 if block <= 2048 else (8 if block <= 8192 else 16)
    if rows.shape[0] > 0:
        _fake_quant_row_kernel[(rows.shape[0],)](
            rows,
            out,
            channels,
            rows.stride(0),
            out.stride(0),
            float(2 ** (bits - 1) - 1),
            float(clip),
            RMS=bool(use_rms),
            MIDRISE=bool(midrise),
            BLOCK=block,
            num_warps=num_warps,
        )
    return out.reshape(shape)


@triton.jit
def _dequant_int4_kernel(P, S, W, half_cols, OFFSET: tl.constexpr, BLOCK: tl.constexpr):
    """P: uint8 (rows, half_cols), two codes per byte (low nibble = even column); S: fp32 (rows,)
    scales;
    W: fp16 (rows, 2 * half_cols) output."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < half_cols
    p = tl.load(P + row * half_cols + offs, mask=mask, other=0).to(tl.int32)
    s = tl.load(S + row)
    lo = ((p & 15).to(tl.float32) - OFFSET) * s
    hi = ((p >> 4).to(tl.float32) - OFFSET) * s
    base = W + row * 2 * half_cols + 2 * offs
    tl.store(base, lo.to(tl.float16), mask=mask)
    tl.store(base + 1, hi.to(tl.float16), mask=mask)


def dequantize_int4_triton(packed, scale, out):
    """Dequantizes packed symmetric 4-bit codes into the preallocated fp16 buffer `out`.

    :param packed: uint8 CUDA tensor of shape (rows, cols // 2)
    :param scale: float32 CUDA tensor with one scale per row
    :param out: fp16 CUDA tensor of shape (rows, cols)
    :return: `out`
    """
    rows, half_cols = packed.shape
    block = 1024
    _dequant_int4_kernel[(rows, triton.cdiv(half_cols, block))](
        packed, scale, out, half_cols, OFFSET=8.0, BLOCK=block, num_warps=4
    )
    return out
