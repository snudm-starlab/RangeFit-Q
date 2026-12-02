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

rangefit/qlinear.py
    - QuantLinear: a linear layer with an online input transform, an activation quantizer and INT4
      weights
"""

import torch
import torch.nn.functional as F
from torch import nn

from rangefit.quantizer import ActQuantizer, pack_int4, quantize_weight_rtn, unpack_int4

try:
    from rangefit import triton_kernels
except ImportError:  # Triton is optional: CPU-only installations use the PyTorch implementation
    triton_kernels = None

# fp16 dequantization buffers shared by all packed layers of the same shape and device
_SHARED_BUFFERS = {}


class ScaledInt4Linear(torch.autograd.Function):
    """y = x @ (C * s)^T + b for packed INT4 codes C and trainable per-row scales s.

    The dequantized weight is not kept for the backward pass: it is recomputed from the codes, so a
    whole decoder layer can be trained with the memory of its INT4 weights.  Because
    y_j = s_j * (x . C_j), the gradient of the scale is dL/ds_j = sum_t dL/dy_tj * y_tj / s_j
    (bias excluded).
    """

    @staticmethod
    def forward(ctx, x, scale, layer):  # pylint: disable=arguments-differ
        """Computes the layer output with the scales `scale` (float32, (out,))."""
        weight = layer.dequantize(scale)
        ctx.save_for_backward(x, scale)
        ctx.layer = layer
        return F.linear(x, weight, layer.bias)

    @staticmethod
    def backward(ctx, grad_out):  # pylint: disable=arguments-differ
        """Returns the gradients of the input and of the scales."""
        x, scale = ctx.saved_tensors
        weight = ctx.layer.dequantize(scale)
        grad_x = grad_out @ weight if ctx.needs_input_grad[0] else None
        rows = tuple(range(grad_out.dim() - 1))
        out_no_bias = F.linear(x, weight).float()
        grad_scale = (grad_out.float() * out_no_bias).sum(rows) / scale
        return grad_x, grad_scale, None


class QuantLinear(nn.Module):
    """Simulated W4A4 linear layer: y = Q_a(pre(x)) @ Q_w(W)^T + b.

    `pre` is an optional online transform (a Hadamard transform whose inverse is fused into W).
    Linear layers that read the same input tensor (q/k/v, gate/up) can share one dictionary in
    `share` so that the input is quantized only once.
    """

    def __init__(self, linear, act_quantizer=None, pre=None):
        """Wraps an nn.Linear.

        :param linear: nn.Linear whose weight and bias are taken over
        :param act_quantizer: ActQuantizer of the input (None = no activation quantization)
        :param pre: optional nn.Module applied to the input before quantization
        """
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.data, requires_grad=False)
        self.bias = (
            None if linear.bias is None else nn.Parameter(linear.bias.data, requires_grad=False)
        )
        self.act_quantizer = act_quantizer if act_quantizer is not None else ActQuantizer(16)
        self.pre = pre
        self.share = None
        self.weight_codes = None
        self.register_buffer("packed_weight", None, persistent=False)
        self.register_buffer("weight_scale", None, persistent=False)
        # log of the multiplicative scale correction, trained by rangefit.scale_refit (None = off)
        self.log_scale = None

    def quantize_input(self, x):
        """Applies the online transform and the activation quantizer (reusing a shared result if
        any).

        :param x: input tensor (..., in_features)
        :return: quantized input tensor
        """
        if self.pre is not None:
            x = self.pre(x)
        if self.share is not None and self.share.get("in") is x:
            return self.share["out"]
        x_q = self.act_quantizer(x)
        if self.share is not None:
            self.share["in"], self.share["out"] = x, x_q
        return x_q

    def forward(self, x):
        """Computes the quantized linear layer.

        :param x: input tensor (..., in_features)
        :return: output tensor (..., out_features)
        """
        if self.log_scale is not None:
            scale = self.weight_scale * torch.exp(self.log_scale)
            return ScaledInt4Linear.apply(self.quantize_input(x), scale, self)
        return F.linear(self.quantize_input(x), self.get_weight(), self.bias)

    @torch.no_grad()
    def quantize_weight(self, bits=4, device="cuda", mse=True):
        """Quantizes the weight with RTN (computed on `device`) and keeps the packed 4-bit codes.

        :param bits: number of weight bits (only 4 is packed)
        :param device: device used for the computation
        :param mse: use the MSE clipping search
        """
        dequant, info = quantize_weight_rtn(self.weight.data.to(device), bits=bits, mse=mse)
        self.weight.data = dequant.to(self.weight.device)
        if bits == 4:
            self.weight_codes = {
                "packed": pack_int4(info["codes"]).cpu(),
                "scale": info["scale"].float().cpu(),
            }

    def load_weight_codes(self, codes):
        """Sets the weight from packed 4-bit codes (as produced by `quantize_weight`).

        :param codes: dict with "packed" (uint8, (out, in // 2)) and "scale" (float32, (out, 1))
        """
        self.weight.data = unpack_int4(codes["packed"], codes["scale"], self.weight.dtype).to(
            self.weight.device
        )
        self.weight_codes = codes

    def to_packed(self, device="cuda"):
        """Stores the weight as packed 4-bit codes on `device` (half a byte per weight).

        The fp16 weight is freed; at every call the codes are dequantized into an fp16 buffer that
        is shared by all layers of the same shape, which keeps the GPU memory close to the 4-bit
        model size. The result is numerically identical to the fp16 fake-quantized weight.

        :param device: device of the packed codes
        """
        if self.weight_codes is None:
            raise RuntimeError(
                "quantize_weight or load_weight_codes must be called before to_packed"
            )
        self.register_buffer(
            "packed_weight", self.weight_codes["packed"].to(device).contiguous(), persistent=False
        )
        self.register_buffer(
            "weight_scale",
            self.weight_codes["scale"].to(device).float().reshape(-1).contiguous(),
            persistent=False,
        )
        self.weight = None
        self.weight_codes = None
        if self.bias is not None:
            self.bias.data = self.bias.data.to(device)

    def _dequant_buffer(self):
        """Returns the shared fp16 buffer for weights of this shape on the device of the codes."""
        key = (self.out_features, self.in_features, str(self.packed_weight.device))
        if key not in _SHARED_BUFFERS:
            _SHARED_BUFFERS[key] = torch.empty(
                self.out_features,
                self.in_features,
                dtype=torch.float16,
                device=self.packed_weight.device,
            )
        return _SHARED_BUFFERS[key]

    def dequantize(self, scale):
        """Dequantizes the packed codes with the per-row scales `scale`.

        :param scale: float32 tensor with one scale per output channel
        :return: fp16 weight matrix (out_features, in_features)
        """
        if self.packed_weight.is_cuda and triton_kernels is not None:
            return triton_kernels.dequantize_int4_triton(
                self.packed_weight, scale.contiguous(), self._dequant_buffer()
            )
        return unpack_int4(self.packed_weight, scale, torch.float16)

    def get_weight(self):
        """Returns the (dequantized) weight matrix used by the GEMM."""
        if self.weight is not None:
            return self.weight
        return self.dequantize(self.weight_scale)

    def extra_repr(self):
        """Returns the module description used by print(module)."""
        has_pre = self.pre is not None
        return f"in_features={self.in_features}, out_features={self.out_features}, pre={has_pre}"


class QuantEmbedding(nn.Module):
    """Token embedding table stored with INT4 weights (one scale per token row).

    Only the rows of the requested tokens are dequantized at every call.
    """

    def __init__(self, embedding):
        """Wraps an nn.Embedding.

        :param embedding: nn.Embedding whose table is taken over
        """
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.weight = nn.Parameter(embedding.weight.data, requires_grad=False)
        self.weight_codes = None
        self.register_buffer("packed_weight", None, persistent=False)
        self.register_buffer("weight_scale", None, persistent=False)

    @torch.no_grad()
    def quantize_weight(self, bits=4, device="cuda", mse=True):
        """Quantizes every embedding row with RTN (same quantizer as the linear weights).

        :param bits: number of bits (only 4 is packed)
        :param device: device used for the computation
        :param mse: use the MSE clipping search
        """
        dequant, info = quantize_weight_rtn(self.weight.data.to(device), bits=bits, mse=mse)
        self.weight.data = dequant.to(self.weight.device)
        if bits == 4:
            self.weight_codes = {
                "packed": pack_int4(info["codes"]).cpu(),
                "scale": info["scale"].float().cpu(),
            }

    def load_weight_codes(self, codes):
        """Sets the table from packed 4-bit codes.

        :param codes: dict with "packed" (uint8) and "scale" (float32, (rows, 1))
        """
        self.weight.data = unpack_int4(codes["packed"], codes["scale"], self.weight.dtype).to(
            self.weight.device
        )
        self.weight_codes = codes

    def to_packed(self, device="cuda"):
        """Stores the table as packed 4-bit codes on `device` and frees the fp16 table.

        :param device: device of the packed codes
        """
        if self.weight_codes is None:
            raise RuntimeError("quantize_weight or load_weight_codes must be called first")
        packed = self.weight_codes["packed"].to(device).contiguous()
        self.register_buffer("packed_weight", packed, persistent=False)
        scale = self.weight_codes["scale"].to(device).float().reshape(-1).contiguous()
        self.register_buffer("weight_scale", scale, persistent=False)
        self.weight = None
        self.weight_codes = None

    def forward(self, ids):
        """Looks up (and dequantizes) the embeddings of `ids`.

        :param ids: LongTensor of token ids
        :return: tensor (*ids.shape, embedding_dim) in fp16
        """
        if self.weight is not None:
            return F.embedding(ids, self.weight)
        flat = ids.reshape(-1)
        rows = unpack_int4(self.packed_weight[flat], self.weight_scale[flat], torch.float16)
        return rows.reshape(*ids.shape, self.embedding_dim)

    def extra_repr(self):
        """Returns the module description used by print(module)."""
        return f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}"
