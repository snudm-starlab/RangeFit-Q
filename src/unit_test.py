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

unit_test.py
    - Unit tests of RangeFit-Q (Hadamard transforms, rotations, quantizers, QuantLinear, LLaVA model,
      prompting, ScienceQA utilities, decoding engine, command-line interface)

Run from the src directory:
    python -m unittest unit_test.py
"""
import math
import unittest

import torch

from rangefit import hadamard


class TestHadamard(unittest.TestCase):
    """Tests of rangefit.hadamard."""

    def test_is_prime(self):
        """is_prime recognizes small primes and composites."""
        primes = [n for n in range(30) if hadamard.is_prime(n)]
        self.assertEqual(primes, [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])

    def test_sylvester_orthogonal(self):
        """Sylvester matrices satisfy H H^T = n I."""
        for order in (1, 2, 4, 64):
            mat = hadamard.sylvester_matrix(order)
            self.assertTrue(torch.equal(mat @ mat.t(), order * torch.eye(order, dtype=torch.float64)))

    def test_sylvester_rejects_non_power_of_two(self):
        """Sylvester construction fails for sizes that are not powers of two."""
        with self.assertRaises(ValueError):
            hadamard.sylvester_matrix(12)

    def test_paley_orthogonal(self):
        """Paley-I matrices of order q + 1 satisfy H H^T = (q + 1) I and have +-1 entries."""
        for prime in (3, 7, 11, 19, 43, 107):
            mat = hadamard.paley_matrix(prime)
            order = prime + 1
            self.assertTrue(torch.equal(mat @ mat.t(), order * torch.eye(order, dtype=torch.float64)))
            self.assertTrue(torch.equal(mat.abs(), torch.ones(order, order, dtype=torch.float64)))

    def test_paley_rejects_bad_prime(self):
        """Paley-I construction needs a prime q = 3 mod 4."""
        for value in (5, 9, 13):
            with self.assertRaises(ValueError):
                hadamard.paley_matrix(value)

    def test_factor_llava_sizes(self):
        """The sizes of LLaVA-13B factor as expected."""
        self.assertEqual(hadamard.hadamard_factor(5120), (20, 256))
        self.assertEqual(hadamard.hadamard_factor(13824), (108, 128))
        self.assertEqual(hadamard.hadamard_factor(1024), (1, 1024))
        self.assertEqual(hadamard.hadamard_factor(40), (20, 2))

    def test_factor_impossible(self):
        """Sizes without a Paley factor raise an error."""
        with self.assertRaises(ValueError):
            hadamard.hadamard_factor(10)

    def test_matrix_orthonormal(self):
        """hadamard_matrix is orthonormal."""
        for size in (12, 20, 40, 128, 160):
            mat = hadamard.hadamard_matrix(size)
            self.assertTrue(torch.allclose(mat @ mat.t(), torch.eye(size, dtype=torch.float64)))

    def test_transform_matches_matrix(self):
        """hadamard_transform(x) equals x @ H for several sizes and batch shapes."""
        for size in (12, 40, 128, 160, 5120):
            x = torch.randn(2, 3, size, dtype=torch.float64)
            expected = x @ hadamard.hadamard_matrix(size)
            self.assertTrue(torch.allclose(hadamard.hadamard_transform(x), expected))

    def test_transform_is_involution_up_to_transpose(self):
        """Applying H and then H^T recovers the input."""
        x = torch.randn(4, 160, dtype=torch.float64)
        mat = hadamard.hadamard_matrix(160)
        self.assertTrue(torch.allclose(hadamard.hadamard_transform(x) @ mat.t(), x))

    def test_transform_preserves_norm(self):
        """The orthonormal transform preserves the Euclidean norm of every row."""
        x = torch.randn(8, 40, dtype=torch.float64)
        y = hadamard.hadamard_transform(x)
        self.assertTrue(torch.allclose(y.norm(dim=-1), x.norm(dim=-1)))

    def test_online_full(self):
        """OnlineHadamard in full mode equals hadamard_transform."""
        x = torch.randn(2, 5, 160, dtype=torch.float64)
        module = hadamard.OnlineHadamard(160, "full")
        self.assertTrue(torch.allclose(module(x), hadamard.hadamard_transform(x)))

    def test_online_heads(self):
        """OnlineHadamard in heads mode equals x @ (H_heads kron I_head_dim)."""
        heads, head_dim = 4, 20
        x = torch.randn(2, 3, heads * head_dim, dtype=torch.float64)
        expected = x @ torch.kron(hadamard.hadamard_matrix(heads), torch.eye(head_dim, dtype=torch.float64))
        module = hadamard.OnlineHadamard(heads * head_dim, "heads", heads)
        self.assertTrue(torch.allclose(module(x), expected))

    def test_online_invalid_arguments(self):
        """OnlineHadamard validates its mode and number of heads."""
        with self.assertRaises(ValueError):
            hadamard.OnlineHadamard(40, "rows")
        with self.assertRaises(ValueError):
            hadamard.OnlineHadamard(40, "heads", 3)

    def test_spreads_outlier(self):
        """A single large channel is spread evenly over all channels (the motivation of the rotation)."""
        x = torch.zeros(1, 128, dtype=torch.float64)
        x[0, 7] = 100.0
        y = hadamard.hadamard_transform(x)
        self.assertTrue(torch.allclose(y.abs(), torch.full_like(y, 100.0 / math.sqrt(128))))


if __name__ == "__main__":
    unittest.main()
