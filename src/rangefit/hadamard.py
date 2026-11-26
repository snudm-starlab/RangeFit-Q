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

rangefit/hadamard.py
    - Hadamard matrices of non-power-of-two sizes and fast Hadamard transforms

A Hadamard matrix of size n = K * M is built as the Kronecker product of a Paley-I matrix of order K
(K - 1 is a prime with K - 1 = 3 mod 4) and a Sylvester matrix of order M (a power of two).
All transforms in this module are orthonormal (scaled by 1 / sqrt(n)).
"""
import functools
import math

import torch


def is_prime(value):
    """Returns True if `value` is a prime number.

    :param value: integer to test
    :return: whether `value` is prime
    """
    if value < 2:
        return False
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 1
    return True


def sylvester_matrix(order):
    """Builds the (unnormalized) Sylvester Hadamard matrix of a power-of-two order.

    :param order: size of the matrix, a power of two
    :return: float64 tensor of shape (order, order) with entries +-1
    """
    mat = torch.ones(1, 1, dtype=torch.float64)
    while mat.shape[0] < order:
        mat = torch.cat([torch.cat([mat, mat], 1), torch.cat([mat, -mat], 1)], 0)
    if mat.shape[0] != order:
        raise ValueError(f"Sylvester construction needs a power of two, got {order}")
    return mat


def paley_matrix(prime):
    """Builds the (unnormalized) Paley-I Hadamard matrix of order prime + 1.

    :param prime: a prime q with q = 3 mod 4
    :return: float64 tensor of shape (q + 1, q + 1) with entries +-1
    """
    if not is_prime(prime) or prime % 4 != 3:
        raise ValueError(f"Paley-I construction needs a prime q = 3 mod 4, got {prime}")
    chi = [0] + [1 if pow(a, (prime - 1) // 2, prime) == 1 else -1 for a in range(1, prime)]
    order = prime + 1
    mat = torch.zeros(order, order, dtype=torch.float64)
    mat[0, 1:] = 1
    mat[1:, 0] = -1
    idx = torch.arange(prime)
    mat[1:, 1:] = torch.tensor(chi, dtype=torch.float64)[(idx[None, :] - idx[:, None]) % prime]
    mat += torch.eye(order, dtype=torch.float64)
    return mat


@functools.lru_cache(maxsize=None)
def hadamard_factor(size):
    """Splits `size` into (K, M) with size = K * M, M a power of two and K a Paley order (or 1).

    M is taken as large as possible; factors of two are moved from M to K until K - 1 is a prime
    with K - 1 = 3 mod 4.

    :param size: dimension of the Hadamard transform
    :return: tuple (K, M)
    """
    pow2 = 1
    while size % (2 * pow2) == 0:
        pow2 *= 2
    rest = size // pow2
    if rest == 1:
        return 1, pow2
    while pow2 >= 1:
        if is_prime(rest - 1) and (rest - 1) % 4 == 3:
            return rest, pow2
        rest *= 2
        pow2 //= 2
    raise ValueError(f"no Hadamard construction for size {size}")


@functools.lru_cache(maxsize=None)
def _factor_matrices(size, device_str):
    """Returns the unnormalized (Paley, Sylvester) factors of the size-`size` Hadamard matrix."""
    paley_order, pow2 = hadamard_factor(size)
    left = paley_matrix(paley_order - 1) if paley_order > 1 else torch.ones(1, 1, dtype=torch.float64)
    right = sylvester_matrix(pow2)
    return left.to(device_str), right.to(device_str)


def hadamard_matrix(size, dtype=torch.float64, device="cpu"):
    """Builds the orthonormal Hadamard matrix H_n = (H_K kron H_M) / sqrt(n).

    :param size: dimension n
    :param dtype: dtype of the returned matrix
    :param device: device of the returned matrix
    :return: tensor of shape (size, size) with H @ H^T = I
    """
    left, right = _factor_matrices(size, str(device))
    return (torch.kron(left, right) / math.sqrt(size)).to(dtype)


@functools.lru_cache(maxsize=None)
def _scaled_factors(size, device_str, dtype):
    """Returns (A^T / sqrt(K), B / sqrt(M)) in `dtype`, where H_n = kron(A, B) / sqrt(n)."""
    paley_order, pow2 = hadamard_factor(size)
    left, right = _factor_matrices(size, device_str)
    left_t = (left.t() / math.sqrt(paley_order)).to(dtype).contiguous()
    right = (right / math.sqrt(pow2)).to(dtype).contiguous()
    return left_t, right


def hadamard_transform(x, size=None):
    """Computes x @ H_n along the last dimension without forming H_n.

    Viewing the last dimension of x as a (K, M) matrix X, x @ kron(A, B) equals A^T X B.
    The computation runs in x.dtype (use float32/float64 for offline weight transforms).

    :param x: input tensor whose last dimension is `size`
    :param size: transform size (defaults to x.shape[-1])
    :return: tensor of the same shape as x
    """
    size = size or x.shape[-1]
    paley_order, pow2 = hadamard_factor(size)
    shape = x.shape
    mat = x.reshape(*shape[:-1], paley_order, pow2)
    left_t, right = _scaled_factors(size, str(x.device), x.dtype)
    if pow2 > 1:
        mat = mat @ right
    if paley_order > 1:
        mat = left_t @ mat
    return mat.reshape(shape)


class OnlineHadamard(torch.nn.Module):
    """Hadamard transform applied online (at inference time) to the input of a linear layer.

    mode "full": x @ H_n over the whole last dimension (used before down_proj and the projector).
    mode "heads": the last dimension is viewed as (num_heads, head_dim) and the Hadamard transform
    mixes the heads axis only (used before o_proj).
    The transform runs in the input dtype (fp16 matmuls with fp32 accumulation on GPUs).
    """

    def __init__(self, size, mode="full", num_heads=None):
        """Creates the module.

        :param size: dimension of the input features
        :param mode: "full" or "heads"
        :param num_heads: number of attention heads (mode "heads" only)
        """
        super().__init__()
        if mode not in ("full", "heads"):
            raise ValueError(f"unknown mode {mode}")
        if mode == "heads" and (num_heads is None or size % num_heads != 0):
            raise ValueError("mode 'heads' needs num_heads dividing size")
        self.size = size
        self.mode = mode
        self.num_heads = num_heads

    def forward(self, x):
        """Applies the transform.

        :param x: tensor whose last dimension is `size`
        :return: transformed tensor of the same shape
        """
        if self.mode == "full":
            return hadamard_transform(x, self.size)
        shape = x.shape
        mat = x.reshape(*shape[:-1], self.num_heads, shape[-1] // self.num_heads).transpose(-1, -2)
        return hadamard_transform(mat, self.num_heads).transpose(-1, -2).reshape(shape)

    def extra_repr(self):
        """Returns the module description used by print(module)."""
        return f"size={self.size}, mode={self.mode}, num_heads={self.num_heads}"
