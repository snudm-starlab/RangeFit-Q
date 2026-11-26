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
