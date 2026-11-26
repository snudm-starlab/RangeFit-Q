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

rangefit/rotation.py
    - Computational-invariance rotations of LLaVA-LLaMA (QuaRot-style), fused into the weights
      offline

The residual stream is rotated by an orthogonal matrix R1 (a randomized Hadamard matrix).  R1 is
fused into the token embeddings, the multimodal projector output, the input side of every
q/k/v/gate/up projection, the output side of every o/down projection and the lm_head.  RMSNorm gains
are absorbed into the following linear layers first, so that RMSNorm(x R1) = RMSNorm(x) R1 holds.  A
per-head rotation R2 is fused into v_proj (output side) and o_proj (input side).  Online Hadamard
transforms (applied at run time in front of o_proj, down_proj and the projector) are matched by
fusing the same transform into the input side of those weights, so the full-precision model computes
exactly the same function.
"""

import torch

from rangefit.hadamard import hadamard_transform


def random_signs(size, seed):
    """Draws a reproducible vector of random signs.

    :param size: length of the vector
    :param seed: seed of the random generator
    :return: float64 tensor of shape (size,) with entries +-1
    """
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (size,), generator=generator) * 2 - 1).double()


def random_hadamard_matrix(size, seed=0, device="cpu"):
    """Builds the randomized orthogonal Hadamard matrix diag(s) @ H_n.

    :param size: dimension n
    :param seed: seed of the random signs s
    :param device: device on which the matrix is built
    :return: float64 tensor of shape (size, size)
    """
    signs = random_signs(size, seed).to(device)
    return hadamard_transform(torch.eye(size, dtype=torch.float64, device=device) * signs, size)


def _scale_input_columns(linear, gain):
    """Multiplies the input columns of `linear` by `gain` (computed in float64)."""
    weight = linear.weight.data
    linear.weight.data = (weight.double() * gain[None]).to(weight.dtype)


@torch.no_grad()
def fuse_rmsnorm(model):
    """Absorbs every RMSNorm gain into the linear layers that read the normalized activations.

    After this call all RMSNorm weights are one, which makes RMSNorm commute with the residual
    rotation.

    :param model: LLaVA-LLaMA model (modified in place)
    """
    decoder = model.get_model()
    for layer in decoder.layers:
        gain = layer.input_layernorm.weight.data.double()
        for linear in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            _scale_input_columns(linear, gain)
        layer.input_layernorm.weight.data.fill_(1.0)
        gain = layer.post_attention_layernorm.weight.data.double()
        for linear in (layer.mlp.gate_proj, layer.mlp.up_proj):
            _scale_input_columns(linear, gain)
        layer.post_attention_layernorm.weight.data.fill_(1.0)
    _scale_input_columns(model.lm_head, decoder.norm.weight.data.double())
    decoder.norm.weight.data.fill_(1.0)


def _transform_weight(linear, device, right=None, left=None, bias_right=None):
    """Replaces W by left @ (W @ right) (computed in float64 on `device`, stored in fp16).

    :param linear: nn.Linear to modify in place
    :param device: device used for the computation
    :param right: (in, in) matrix or a callable applied to the rows of W
    :param left: (out, out) matrix applied on the output side
    :param bias_right: (out, out) matrix applied to the bias (b <- b @ bias_right)
    """
    weight = linear.weight.data.to(device).double()
    if right is not None:
        weight = right(weight) if callable(right) else weight @ right
    if left is not None:
        weight = left @ weight
    linear.weight.data = weight.to(torch.float16).to(linear.weight.device)
    if linear.bias is not None and bias_right is not None:
        bias = linear.bias.data.to(device).double() @ bias_right
        linear.bias.data = bias.to(torch.float16).to(linear.bias.device)


def _rotate_rows(weight, rotation, device, block):
    """In-place weight <- weight @ rotation, processed `block` rows at a time to bound GPU
    memory."""
    for start in range(0, weight.shape[0], block):
        rows = weight[start : start + block].to(device).double() @ rotation
        weight[start : start + block] = rows.to(weight.dtype).to(weight.device)


def _full_hadamard(weight):
    """Right-multiplies the rows of `weight` by the Hadamard matrix of their length."""
    return hadamard_transform(weight, weight.shape[1])


def _rotate_attention(attn, rot1, rot2, num_heads, device):
    """Fuses R1 (residual), R2 (per head) and the online per-head Hadamard into one attention
    block."""
    hidden = rot1.shape[0]
    head_dim = hidden // num_heads
    for linear in (attn.q_proj, attn.k_proj):
        _transform_weight(linear, device, right=rot1)
    # v_proj: residual rotation on the input side, R2^T per head on the output side
    weight = attn.v_proj.weight.data.to(device).double() @ rot1
    if rot2 is not None:
        weight = (rot2.t() @ weight.view(-1, head_dim, hidden)).reshape(-1, hidden)
    attn.v_proj.weight.data = weight.to(torch.float16).to(attn.v_proj.weight.device)
    # o_proj: R2 per head, then the Hadamard over heads that is applied online, then R1^T
    weight = attn.o_proj.weight.data.to(device).double()
    if rot2 is not None:
        weight = (weight.view(hidden, num_heads, head_dim) @ rot2).reshape(hidden, hidden)
    weight = weight.view(hidden, num_heads, head_dim).transpose(1, 2)
    weight = hadamard_transform(weight, num_heads).transpose(1, 2).reshape(hidden, hidden)
    weight = rot1.t() @ weight
    attn.o_proj.weight.data = weight.to(torch.float16).to(attn.o_proj.weight.device)


def _rotate_mlp(mlp, rot1, device):
    """Fuses R1 and the online Hadamard of down_proj into one MLP block."""
    for linear in (mlp.gate_proj, mlp.up_proj):
        _transform_weight(linear, device, right=rot1)
    weight = mlp.down_proj.weight.data.to(device).double()
    weight = rot1.t() @ hadamard_transform(weight, weight.shape[1])
    mlp.down_proj.weight.data = weight.to(torch.float16).to(mlp.down_proj.weight.device)


@torch.no_grad()
def rotate_model(model, rot1, rot2=None, rotate_projector_input=True, device="cuda"):
    """Fuses the residual rotation R1, the per-head rotation R2 and the online Hadamards into the
    weights.

    `fuse_rmsnorm` must be called first.  Weights are processed one layer at a time in float64 on
    `device` and written back in fp16 to their original device.

    :param model: LLaVA-LLaMA model (modified in place)
    :param rot1: (hidden, hidden) float64 orthogonal matrix
    :param rot2: (head_dim, head_dim) float64 orthogonal matrix or None
    :param rotate_projector_input: fuse the online Hadamard of the projector input (set it when the
        projector is quantized, because the quantized projector applies the matching online
        Hadamard)
    :param device: device used for the computation
    """
    decoder = model.get_model()
    num_heads = model.config.num_attention_heads
    rot1 = rot1.to(device)
    rot2 = rot2.to(device) if rot2 is not None else None
    _rotate_rows(decoder.embed_tokens.weight.data, rot1, device, 4096)
    projector = decoder.mm_projector
    linears = [m for m in projector.modules() if isinstance(m, torch.nn.Linear)]
    _transform_weight(linears[-1], device, left=rot1.t(), bias_right=rot1)
    if rotate_projector_input:
        _transform_weight(linears[0], device, right=_full_hadamard)
    for layer in decoder.layers:
        _rotate_attention(layer.self_attn, rot1, rot2, num_heads, device)
        _rotate_mlp(layer.mlp, rot1, device)
    _rotate_rows(model.lm_head.weight.data, rot1, device, 8192)
