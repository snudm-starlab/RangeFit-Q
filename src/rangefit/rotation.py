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

rangefit/rotation.py
    - Computational-invariance rotations of LLaVA-LLaMA (QuaRot-style), fused into the weights offline

The residual stream is rotated by an orthogonal matrix R1 (a randomized Hadamard matrix).  R1 is fused
into the token embeddings, the multimodal projector output, the input side of every q/k/v/gate/up
projection, the output side of every o/down projection and the lm_head.  RMSNorm gains are absorbed into
the following linear layers first, so that RMSNorm(x R1) = RMSNorm(x) R1 holds.  A per-head rotation R2 is
fused into v_proj (output side) and o_proj (input side).  Online Hadamard transforms (applied at run time in
front of o_proj, down_proj and the projector) are matched by fusing the same transform into the input side
of those weights, so the full-precision model computes exactly the same function.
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
