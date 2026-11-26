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

rangefit/qlinear.py
    - QuantLinear: a linear layer with an online input transform, an activation quantizer and INT4 weights
"""
import torch
import torch.nn.functional as F
from torch import nn

from rangefit.quantizer import ActQuantizer, pack_int4, quantize_weight_rtn, unpack_int4


class QuantLinear(nn.Module):
    """Simulated W4A4 linear layer: y = Q_a(pre(x)) @ Q_w(W)^T + b.

    `pre` is an optional online transform (a Hadamard transform whose inverse is fused into W).
    Linear layers that read the same input tensor (q/k/v, gate/up) can share one dictionary in `share`
    so that the input is quantized only once.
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
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data, requires_grad=False)
        self.act_quantizer = act_quantizer if act_quantizer is not None else ActQuantizer(16)
        self.pre = pre
        self.share = None
        self.weight_codes = None

    def quantize_input(self, x):
        """Applies the online transform and the activation quantizer (reusing a shared result if any).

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
            self.weight_codes = {"packed": pack_int4(info["codes"]).cpu(), "scale": info["scale"].float().cpu()}

    def load_weight_codes(self, codes):
        """Sets the weight from packed 4-bit codes (as produced by `quantize_weight`).

        :param codes: dict with "packed" (uint8, (out, in // 2)) and "scale" (float32, (out, 1))
        """
        self.weight.data = unpack_int4(codes["packed"], codes["scale"], self.weight.dtype).to(self.weight.device)
        self.weight_codes = codes

    def get_weight(self):
        """Returns the (dequantized) weight matrix used by the GEMM."""
        return self.weight

    def extra_repr(self):
        """Returns the module description used by print(module)."""
        return f"in_features={self.in_features}, out_features={self.out_features}, pre={self.pre is not None}"
