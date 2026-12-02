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

unit_test.py
    - Unit tests of RangeFit-Q (Hadamard transforms, rotations, quantizers, QuantLinear, LLaVA
      model, prompting, ScienceQA utilities, decoding engine, scale refit, command-line interface)

Run from the src directory (GPU tests are skipped without CUDA):
    python -m unittest unit_test.py
"""

import dataclasses
import json
import math
import os
import tempfile
import types
import unittest
import unittest.mock

import torch

import demo
import main
import report_compression
import score_results
import verify_targets
from rangefit import (
    compression,
    engine,
    hadamard,
    llava_model,
    prompting,
    qlinear,
    quantize_model,
    quantizer,
    rotation,
    scale_refit,
    scienceqa,
)

HAS_GPU_KERNELS = torch.cuda.is_available() and quantizer.triton_kernels is not None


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
            self.assertTrue(
                torch.equal(mat @ mat.t(), order * torch.eye(order, dtype=torch.float64))
            )

    def test_sylvester_rejects_non_power_of_two(self):
        """Sylvester construction fails for sizes that are not powers of two."""
        with self.assertRaises(ValueError):
            hadamard.sylvester_matrix(12)

    def test_paley_orthogonal(self):
        """Paley-I matrices of order q + 1 satisfy H H^T = (q + 1) I and have +-1 entries."""
        for prime in (3, 7, 11, 19, 43, 107):
            mat = hadamard.paley_matrix(prime)
            order = prime + 1
            self.assertTrue(
                torch.equal(mat @ mat.t(), order * torch.eye(order, dtype=torch.float64))
            )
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
        expected = x @ torch.kron(
            hadamard.hadamard_matrix(heads), torch.eye(head_dim, dtype=torch.float64)
        )
        module = hadamard.OnlineHadamard(heads * head_dim, "heads", heads)
        self.assertTrue(torch.allclose(module(x), expected))

    def test_online_invalid_arguments(self):
        """OnlineHadamard validates its mode and number of heads."""
        with self.assertRaises(ValueError):
            hadamard.OnlineHadamard(40, "rows")
        with self.assertRaises(ValueError):
            hadamard.OnlineHadamard(40, "heads", 3)

    def test_spreads_outlier(self):
        """A single large channel is spread evenly over all channels (the motivation of the
        rotation)."""
        x = torch.zeros(1, 128, dtype=torch.float64)
        x[0, 7] = 100.0
        y = hadamard.hadamard_transform(x)
        self.assertTrue(torch.allclose(y.abs(), torch.full_like(y, 100.0 / math.sqrt(128))))


class TestWeightQuantizer(unittest.TestCase):
    """Tests of the weight quantizer and the 4-bit packing in rangefit.quantizer."""

    def setUp(self):
        """Creates a random fp16 weight."""
        torch.manual_seed(0)
        self.weight = torch.randn(32, 64).half()

    def test_qparams_scale(self):
        """Without clipping the scale maps the row maximum to the largest code 7."""
        scale, qmin, qmax = quantizer.weight_qparams(self.weight.float(), 4)
        self.assertEqual((qmin, qmax), (-8, 7))
        self.assertTrue(torch.allclose(scale[:, 0] * 7, self.weight.float().abs().amax(dim=1)))

    def test_fake_quantize_on_grid(self):
        """Fake-quantized values are integer multiples of the scale within [-8, 7]."""
        weight = self.weight.float()
        scale, qmin, qmax = quantizer.weight_qparams(weight, 4)
        codes = quantizer.fake_quantize_weight(weight, scale, qmin, qmax) / scale
        self.assertTrue(torch.allclose(codes, codes.round(), atol=1e-4))
        self.assertGreaterEqual(codes.min().item(), -8 - 1e-4)
        self.assertLessEqual(codes.max().item(), 7 + 1e-4)

    def test_rtn_levels(self):
        """RTN uses at most 16 distinct levels per row and keeps the dtype."""
        dequant, info = quantizer.quantize_weight_rtn(self.weight, 4)
        self.assertEqual(dequant.dtype, torch.float16)
        for row in info["codes"]:
            self.assertLessEqual(len(torch.unique(row)), 16)
        self.assertTrue(torch.equal(info["codes"], info["codes"].round()))

    def test_rtn_error_small(self):
        """The relative error of 4-bit RTN on a Gaussian weight is around 10 percent."""
        dequant, _ = quantizer.quantize_weight_rtn(self.weight, 4)
        rel = (dequant.float() - self.weight.float()).norm() / self.weight.float().norm()
        self.assertLess(rel.item(), 0.15)

    def test_mse_search_not_worse(self):
        """The clipping search never increases the L_2.4 error of a row."""
        weight = self.weight.float()
        plain, _ = quantizer.quantize_weight_rtn(weight, 4, mse=False)
        searched, _ = quantizer.quantize_weight_rtn(weight, 4, mse=True)
        err_plain = (plain - weight).abs().pow(2.4).sum(dim=1)
        err_searched = (searched - weight).abs().pow(2.4).sum(dim=1)
        self.assertTrue(bool((err_searched <= err_plain + 1e-6).all()))

    def test_mse_search_clips_outlier_row(self):
        """A row with one large outlier gets a clipping ratio below one."""
        weight = torch.randn(1, 256)
        weight[0, 0] = 30.0
        scale, _, _ = quantizer.search_weight_scale(weight, 4)
        self.assertLess(scale.item() * 7, 30.0)

    def test_pack_roundtrip(self):
        """unpack_int4(pack_int4(codes)) reproduces the dequantized RTN weight exactly."""
        dequant, info = quantizer.quantize_weight_rtn(self.weight, 4)
        packed = quantizer.pack_int4(info["codes"])
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(packed.shape), (32, 32))
        self.assertTrue(torch.equal(quantizer.unpack_int4(packed, info["scale"]), dequant))

    def test_pack_layout(self):
        """The even column goes to the low nibble and the odd column to the high nibble."""
        codes = torch.tensor([[-8.0, 7.0, 0.0, -1.0]])
        packed = quantizer.pack_int4(codes)
        self.assertEqual(packed.tolist(), [[0 | (15 << 4), 8 | (7 << 4)]])

    def test_pack_rejects_invalid(self):
        """Packing rejects odd column counts and out-of-range codes."""
        with self.assertRaises(ValueError):
            quantizer.pack_int4(torch.zeros(2, 3))
        with self.assertRaises(ValueError):
            quantizer.pack_int4(torch.full((2, 2), 8.0))


class TestActivationQuantizer(unittest.TestCase):
    """Tests of the per-token activation quantizers in rangefit.quantizer."""

    def setUp(self):
        """Creates Gaussian activations with one outlier token channel."""
        torch.manual_seed(0)
        self.x = torch.randn(6, 512)
        self.x[2, 5] = 12.0

    def test_token_range_max(self):
        """The max-based range is clip * max|x| per token."""
        rng = quantizer.token_range(self.x, 0.9, use_rms=False)
        self.assertTrue(torch.allclose(rng[:, 0], 0.9 * self.x.abs().amax(dim=1)))

    def test_token_range_rms(self):
        """The RangeFit range is min(alpha * RMS, max|x|) per token."""
        rng = quantizer.token_range(self.x, 2.6, use_rms=True)
        rms = self.x.pow(2).mean(dim=1).sqrt()
        expected = torch.minimum(2.6 * rms, self.x.abs().amax(dim=1))
        self.assertTrue(torch.allclose(rng[:, 0], expected))

    def test_token_range_rms_capped(self):
        """For a token with few non-zero entries the RangeFit range is capped at the maximum."""
        x = torch.zeros(1, 4)
        x[0, 0] = 1.0
        self.assertAlmostEqual(quantizer.token_range(x, 2.6, use_rms=True).item(), 1.0)

    def test_integer_grid_levels(self):
        """The default grid produces integer multiples of the token scale in [-8, 7]."""
        out = quantizer.fake_quantize_activation(self.x, 4, 1.0)
        scale = self.x.abs().amax(dim=1, keepdim=True) / 7
        codes = out / scale
        self.assertTrue(torch.allclose(codes, codes.round(), atol=1e-4))
        self.assertLessEqual(codes.abs().max().item(), 8 + 1e-4)

    def test_midrise_levels(self):
        """The midrise grid produces the 16 half-integer levels (k + 0.5) * s with the top level at
        a_t."""
        out = quantizer.fake_quantize_activation(self.x, 4, 2.6, use_rms=True, midrise=True)
        rng = quantizer.token_range(self.x, 2.6, use_rms=True)
        half_codes = out / (rng / 7.5) - 0.5
        self.assertTrue(torch.allclose(half_codes, half_codes.round(), atol=1e-3))
        self.assertGreaterEqual(half_codes.min().item(), -8 - 1e-3)
        self.assertLessEqual(half_codes.max().item(), 7 + 1e-3)
        self.assertTrue(torch.allclose(out.abs().amax(dim=1), rng[:, 0], rtol=1e-5))
        self.assertTrue(bool((out != 0).all()))

    def test_rangefit_lower_error_on_gaussian(self):
        """On Gaussian tokens the RangeFit range has a lower error than the QuaRot range (max *
        0.9)."""
        x = torch.randn(256, 5120)
        err_max = (quantizer.fake_quantize_activation(x, 4, 0.9) - x).pow(2).mean()
        err_fit = (
            (quantizer.fake_quantize_activation(x, 4, 2.6, use_rms=True, midrise=True) - x)
            .pow(2)
            .mean()
        )
        self.assertLess(err_fit.item(), 0.7 * err_max.item())

    def test_dtype_and_shape_preserved(self):
        """Fake quantization keeps the shape and dtype of the input."""
        x = torch.randn(2, 3, 64).half()
        out = quantizer.fake_quantize_activation(x, 4, 2.6, use_rms=True, midrise=True)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.float16)

    def test_zero_token(self):
        """An all-zero token stays finite."""
        out = quantizer.fake_quantize_activation(
            torch.zeros(2, 16), 4, 2.6, use_rms=True, midrise=True
        )
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_more_bits_less_error(self):
        """Eight bits give a much smaller error than four bits."""
        err4 = (quantizer.fake_quantize_activation(self.x, 4, 1.0) - self.x).pow(2).mean()
        err8 = (quantizer.fake_quantize_activation(self.x, 8, 1.0) - self.x).pow(2).mean()
        self.assertLess(err8.item(), err4.item() / 100)

    def test_module_disabled_identity(self):
        """ActQuantizer with 16 bits returns its input unchanged."""
        module = quantizer.ActQuantizer(16)
        self.assertFalse(module.enabled)
        self.assertIs(module(self.x), self.x)

    def test_module_matches_function(self):
        """ActQuantizer on CPU equals the reference function."""
        module = quantizer.ActQuantizer(4, 2.6, use_rms=True, midrise=True)
        expected = quantizer.fake_quantize_activation(self.x, 4, 2.6, True, True)
        self.assertTrue(torch.equal(module(self.x), expected))
        self.assertIn("rms=True", module.extra_repr())

    @unittest.skipUnless(HAS_GPU_KERNELS, "needs a CUDA GPU and Triton")
    def test_triton_matches_torch(self):
        """The Triton kernel matches the PyTorch reference for every range/grid combination."""
        x = (torch.randn(37, 5120) * 3).half().cuda()
        for clip, use_rms, midrise in (
            (0.9, False, False),
            (2.6, True, True),
            (2.6, True, False),
            (1.0, False, True),
        ):
            ref = quantizer.fake_quantize_activation(x, 4, clip, use_rms, midrise).float()
            kernels = quantizer.triton_kernels
            out = kernels.fake_quantize_activation_triton(x, 4, clip, use_rms, midrise).float()
            scale = x.float().abs().amax(dim=1, keepdim=True) / 7
            mismatch = ((out - ref).abs() > 1e-3 * scale + 1e-3).float().mean().item()
            self.assertLess(mismatch, 1e-3)

    @unittest.skipUnless(HAS_GPU_KERNELS, "needs a CUDA GPU and Triton")
    def test_triton_dequant_matches_torch(self):
        """The Triton INT4 dequantization kernel matches unpack_int4 exactly."""
        weight = torch.randn(48, 2048).half()
        dequant, info = quantizer.quantize_weight_rtn(weight, 4)
        packed = quantizer.pack_int4(info["codes"]).cuda()
        out = torch.empty(48, 2048, dtype=torch.float16, device="cuda")
        scale = info["scale"].float().reshape(-1).cuda()
        quantizer.triton_kernels.dequantize_int4_triton(packed, scale, out)
        self.assertTrue(torch.equal(out.cpu(), dequant))


class _CountingQuantizer(torch.nn.Module):
    """Identity activation quantizer that counts its calls (test helper)."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        """Returns x and increments the call counter."""
        self.calls += 1
        return x


class TestQuantLinear(unittest.TestCase):
    """Tests of rangefit.qlinear.QuantLinear."""

    def setUp(self):
        """Creates an fp16 linear layer and an input batch."""
        torch.manual_seed(0)
        self.linear = torch.nn.Linear(64, 48).half()
        self.x = torch.randn(3, 5, 64).half()

    def test_no_quantization_matches_linear(self):
        """Without quantization QuantLinear computes the same output as nn.Linear."""
        module = qlinear.QuantLinear(self.linear)
        self.assertTrue(torch.equal(module(self.x), self.linear(self.x)))

    def test_forward_with_pre_and_quantizer(self):
        """The output equals F.linear(Q_a(pre(x)), W, b)."""
        pre = hadamard.OnlineHadamard(64, "full")
        act = quantizer.ActQuantizer(4, 2.6, use_rms=True, midrise=True)
        module = qlinear.QuantLinear(self.linear, act, pre)
        expected = torch.nn.functional.linear(
            act(pre(self.x)), self.linear.weight, self.linear.bias
        )
        self.assertTrue(torch.equal(module(self.x), expected))

    def test_shared_input_quantized_once(self):
        """Layers sharing an input dictionary quantize the same tensor only once."""
        counter = _CountingQuantizer()
        share = {}
        first = qlinear.QuantLinear(self.linear, counter)
        second = qlinear.QuantLinear(torch.nn.Linear(64, 16).half(), counter)
        first.share = second.share = share
        first(self.x)
        second(self.x)
        self.assertEqual(counter.calls, 1)
        second(self.x.clone())
        self.assertEqual(counter.calls, 2)

    def test_quantize_weight(self):
        """quantize_weight replaces the weight by its RTN version and keeps the packed codes."""
        module = qlinear.QuantLinear(self.linear)
        module.quantize_weight(4, "cpu")
        expected, _ = quantizer.quantize_weight_rtn(self.linear.weight.data, 4)
        self.assertTrue(torch.equal(module.weight.data, expected))
        self.assertEqual(tuple(module.weight_codes["packed"].shape), (48, 32))

    def test_load_weight_codes(self):
        """Codes saved from one layer reproduce the same weight in a fresh layer."""
        source = qlinear.QuantLinear(self.linear)
        source.quantize_weight(4, "cpu")
        target = qlinear.QuantLinear(torch.nn.Linear(64, 48).half())
        target.load_weight_codes(source.weight_codes)
        self.assertTrue(torch.equal(target.weight.data, source.weight.data))

    def test_packed_matches_unpacked(self):
        """After to_packed the layer computes exactly the same output and frees the fp16 weight."""
        module = qlinear.QuantLinear(self.linear, quantizer.ActQuantizer(4, 0.9))
        module.quantize_weight(4, "cpu")
        before = module(self.x)
        module.to_packed("cpu")
        self.assertIsNone(module.weight)
        self.assertEqual(module.packed_weight.dtype, torch.uint8)
        self.assertTrue(torch.equal(module(self.x), before))

    def test_to_packed_requires_codes(self):
        """to_packed fails if the weight has not been quantized."""
        with self.assertRaises(RuntimeError):
            qlinear.QuantLinear(self.linear).to_packed("cpu")

    def test_extra_repr(self):
        """The module description shows the feature sizes."""
        self.assertIn("in_features=64", qlinear.QuantLinear(self.linear).extra_repr())

    @unittest.skipUnless(HAS_GPU_KERNELS, "needs a CUDA GPU and Triton")
    def test_packed_on_gpu(self):
        """Packed weights on the GPU (Triton dequantization) give the same output as fp16
        weights."""
        module = qlinear.QuantLinear(self.linear, quantizer.ActQuantizer(4, 2.6, True, True))
        module.quantize_weight(4, "cuda")
        x = self.x.cuda()
        before = qlinear.QuantLinear(self.linear, module.act_quantizer)
        before.weight.data = module.weight.data.clone()
        expected = before.cuda()(x)
        module.to_packed("cuda")
        self.assertTrue(torch.equal(module(x), expected))


def tiny_config(**overrides):
    """Returns the configuration of a tiny LLaVA-LLaMA model (sizes with non-power-of-two
    Hadamards)."""
    values = {
        "vocab_size": 96,
        "hidden_size": 80,
        "intermediate_size": 160,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 256,
        "mm_hidden_size": 24,
        "rms_norm_eps": 1e-6,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mm_vision_tower": "",
        "mm_vision_select_layer": -2,
        "mm_vision_select_feature": "patch",
    }
    values.update(overrides)
    return llava_model.LlavaConfig(**values)


def tiny_llava(seed=0, **overrides):
    """Builds a random fp16 tiny LLaVA-LLaMA model (random RMSNorm gains, no vision tower)."""
    torch.manual_seed(seed)
    model = llava_model.LlavaLlamaForCausalLM(tiny_config(**overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.uniform_(0.5, 1.5)
            else:
                param.normal_(0.0, 0.2)
    return model.half().eval()


_CORPUS = (
    "Which figure of speech is used in this text? Context: N/A\n"
    "Options: (A) chiasmus (B) apostrophe\n"
    "Which tense does the sentence use? Mona will place the pan on the stove.\n"
    "LECTURE: Figures of speech are words or phrases that use language in a nonliteral way.\n"
    "SOLUTION: The text uses apostrophe, a direct address to an absent person. ANSWER: B.\n"
    "A chat between a curious human and an artificial intelligence assistant. USER: ASSISTANT:\n"
)


class _Assets:
    """Lazily created test assets: tiny CLIP model, tiny tokenizer, tiny LLaVA checkpoint, tiny
    ScienceQA."""

    _dir = None

    @classmethod
    def root(cls):
        """Creates (once) and returns the asset directory."""
        if cls._dir is None:
            cls._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
            cls._build(cls._dir.name)
        return cls._dir.name

    @staticmethod
    def _build(root):
        """Writes all assets below `root`."""
        # pylint: disable=import-outside-toplevel
        import sentencepiece as spm
        from PIL import Image
        from transformers import (
            CLIPImageProcessor,
            CLIPVisionConfig,
            CLIPVisionModel,
            LlamaTokenizer,
        )

        clip_dir = os.path.join(root, "clip")
        vision = CLIPVisionModel(
            CLIPVisionConfig(
                hidden_size=24,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=2,
                image_size=32,
                patch_size=8,
            )
        )
        vision.save_pretrained(clip_dir)
        CLIPImageProcessor(
            size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
        ).save_pretrained(clip_dir)
        corpus = os.path.join(root, "corpus.txt")
        with open(corpus, "w", encoding="utf-8") as file:
            file.write(_CORPUS * 4)
        spm.SentencePieceTrainer.train(
            input=corpus,
            model_prefix=os.path.join(root, "sp"),
            vocab_size=96,
            model_type="bpe",
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            hard_vocab_limit=False,
            minloglevel=2,
        )
        model_dir = os.path.join(root, "llava")
        LlamaTokenizer(vocab_file=os.path.join(root, "sp.model")).save_pretrained(model_dir)
        model = tiny_llava(mm_vision_tower=clip_dir)
        model.save_pretrained(model_dir)
        data_dir = os.path.join(root, "scienceqa")
        problems = {
            "1": {
                "question": "Which tense does the sentence use?",
                "hint": "Mona will place the pan.",
                "choices": ["past tense", "future tense", "present tense"],
                "answer": 1,
                "image": None,
                "subject": "language science",
                "grade": "grade4",
                "lecture": "",
                "solution": "",
            },
            "2": {
                "question": "Which figure of speech is used?",
                "hint": "",
                "choices": ["chiasmus", "apostrophe"],
                "answer": 1,
                "image": "image.png",
                "subject": "natural science",
                "grade": "grade8",
                "lecture": "",
                "solution": "",
            },
            "3": {
                "question": "Which word is a noun?",
                "hint": "",
                "choices": ["run", "pan"],
                "answer": 1,
                "image": None,
                "subject": "social science",
                "grade": "grade11",
                "lecture": "",
                "solution": "",
            },
        }
        os.makedirs(os.path.join(data_dir, "images", "test", "2"))
        Image.new("RGB", (40, 36), (200, 30, 90)).save(
            os.path.join(data_dir, "images", "test", "2", "image.png")
        )
        with open(os.path.join(data_dir, "problems.json"), "w", encoding="utf-8") as file:
            json.dump(problems, file)
        with open(os.path.join(data_dir, "pid_splits.json"), "w", encoding="utf-8") as file:
            json.dump({"train": [], "val": ["3"], "test": ["1", "2", "3"]}, file)

    @classmethod
    def path(cls, name):
        """Returns the path of one asset ("clip", "llava", "scienceqa")."""
        return os.path.join(cls.root(), name)


class _FakeTokenizer:
    """Minimal tokenizer: one id per character, BOS = 1, EOS = 2 (test helper)."""

    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text):
        """Tokenizes `text` into BOS + character codes (mod 90, shifted by 3)."""
        return types.SimpleNamespace(input_ids=[1] + [3 + ord(c) % 90 for c in text])

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        """Decodes ids into a space-separated string (special tokens dropped)."""
        del skip_special_tokens
        return " ".join(str(i) for i in ids if i > 2)


def reference_logits(model, input_ids):
    """Computes the logits with the Hugging Face LlamaModel forward (no engine, no KV cache)."""
    with torch.no_grad():
        hidden = model.get_model()(input_ids=input_ids).last_hidden_state
        return model.lm_head(hidden).float()


def relative_error(actual, expected):
    """Maximum absolute difference divided by the maximum magnitude of `expected`."""
    return ((actual - expected).abs().max() / expected.abs().max()).item()


class TestRotation(unittest.TestCase):
    """Tests of rangefit.rotation (computational invariance of the rotated model)."""

    def setUp(self):
        """Creates a tiny model and a random token sequence."""
        self.model = tiny_llava()
        self.ids = torch.randint(3, 96, (2, 9))

    def test_random_signs(self):
        """random_signs is reproducible, has +-1 entries and depends on the seed."""
        first = rotation.random_signs(64, 0)
        self.assertTrue(torch.equal(first, rotation.random_signs(64, 0)))
        self.assertTrue(torch.equal(first.abs(), torch.ones(64, dtype=torch.float64)))
        self.assertFalse(torch.equal(first, rotation.random_signs(64, 1)))

    def test_random_hadamard_orthogonal(self):
        """The randomized Hadamard matrix is orthogonal and equals diag(s) H."""
        mat = rotation.random_hadamard_matrix(80, seed=3)
        self.assertTrue(torch.allclose(mat @ mat.t(), torch.eye(80, dtype=torch.float64)))
        expected = torch.diag(rotation.random_signs(80, 3)) @ hadamard.hadamard_matrix(80)
        self.assertTrue(torch.allclose(mat, expected))

    def test_fuse_rmsnorm_invariance(self):
        """Fusing the RMSNorm gains keeps the logits and sets all gains to one."""
        expected = reference_logits(self.model, self.ids)
        rotation.fuse_rmsnorm(self.model)
        self.assertLess(relative_error(reference_logits(self.model, self.ids), expected), 1e-2)
        for layer in self.model.get_model().layers:
            self.assertTrue(bool((layer.input_layernorm.weight == 1).all()))
        self.assertTrue(bool((self.model.get_model().norm.weight == 1).all()))

    def test_rotation_invariance(self):
        """The rotated model with online Hadamards (no quantization) computes the same logits."""
        expected = reference_logits(self.model, self.ids)
        config = quantize_model.QuantConfig(w_bits=16, a_bits=16)
        quantize_model.apply_rotation(self.model, config, device="cpu")
        quantize_model.wrap_linears(self.model, config, rotated=True)
        self.assertLess(relative_error(reference_logits(self.model, self.ids), expected), 2e-2)

    def test_rotation_changes_weights(self):
        """The rotation really modifies the weights (the test above is not trivial)."""
        before = self.model.get_model().layers[0].self_attn.q_proj.weight.data.clone()
        quantize_model.apply_rotation(self.model, quantize_model.QuantConfig(), device="cpu")
        after = self.model.get_model().layers[0].self_attn.q_proj.weight.data
        self.assertGreater((after.float() - before.float()).abs().max().item(), 1e-2)

    def test_projector_invariance(self):
        """The rotated projector with its online input Hadamard outputs the original output times
        R1."""
        features = torch.randn(3, 24).half()
        expected = self.model.get_model().mm_projector(features).double()
        config = quantize_model.QuantConfig(w_bits=16, a_bits=16)
        quantize_model.apply_rotation(self.model, config, device="cpu")
        quantize_model.wrap_linears(self.model, config, rotated=True)
        rot1 = rotation.random_hadamard_matrix(80, config.rot_seed)
        actual = self.model.get_model().mm_projector(features).double()
        self.assertLess(relative_error(actual, expected @ rot1), 1e-2)


class TestQuantizeModel(unittest.TestCase):
    """Tests of the W4A4 pipeline in rangefit.quantize_model."""

    def setUp(self):
        """Creates a tiny model and a random token sequence."""
        self.model = tiny_llava()
        self.ids = torch.randint(3, 96, (2, 9))

    def test_presets(self):
        """The presets encode QuaRot (max * 0.9) and RangeFit-Q (2.6 * RMS, midrise)."""
        quarot, rangefit = quantize_model.PRESETS["quarot"], quantize_model.PRESETS["rangefit"]
        self.assertEqual((quarot.act_clip, quarot.act_rms, quarot.act_midrise), (0.9, False, False))
        self.assertEqual(
            (rangefit.act_clip, rangefit.act_rms, rangefit.act_midrise), (2.6, True, True)
        )
        self.assertEqual((rangefit.w_bits, rangefit.a_bits), (4, 4))

    def test_submodule_helpers(self):
        """get_submodule and set_submodule follow dotted paths."""
        layer = self.model.get_model().layers[0]
        self.assertIs(quantize_model.get_submodule(layer, "mlp.up_proj"), layer.mlp.up_proj)
        new = torch.nn.Linear(80, 160)
        quantize_model.set_submodule(layer, "mlp.up_proj", new)
        self.assertIs(layer.mlp.up_proj, new)

    def test_wrap_linears(self):
        """Every decoder linear and the projector become QuantLinear with the right online
        transforms."""
        quantize_model.wrap_linears(self.model, quantize_model.PRESETS["rangefit"], rotated=True)
        found = quantize_model.quant_linears(self.model)
        self.assertEqual(len(found), 2 * 7 + 1)
        self.assertEqual(found[-1][0], "mm_projector")
        layer = self.model.get_model().layers[0]
        self.assertEqual(layer.self_attn.o_proj.pre.mode, "heads")
        self.assertEqual(layer.mlp.down_proj.pre.size, 160)
        self.assertIsNone(layer.self_attn.q_proj.pre)
        self.assertIs(layer.self_attn.q_proj.share, layer.self_attn.v_proj.share)
        self.assertIs(layer.mlp.gate_proj.share, layer.mlp.up_proj.share)
        self.assertIsNone(layer.self_attn.o_proj.share)
        self.assertTrue(layer.mlp.up_proj.act_quantizer.use_rms)

    def test_wrap_without_rotation(self):
        """Without rotation no online Hadamard is inserted."""
        quantize_model.wrap_linears(self.model, quantize_model.PRESETS["quarot"], rotated=False)
        self.assertTrue(
            all(module.pre is None for _, module in quantize_model.quant_linears(self.model))
        )

    def test_wrap_rejects_mlp_projector(self):
        """Only the linear projector of LLaVA-v1 is supported."""
        self.model.get_model().mm_projector = torch.nn.Sequential(torch.nn.Linear(24, 80))
        with self.assertRaises(NotImplementedError):
            quantize_model.wrap_linears(
                self.model, quantize_model.PRESETS["rangefit"], rotated=True
            )

    def test_quantize_weights(self):
        """quantize_weights stores INT4 codes for every QuantLinear."""
        config = quantize_model.PRESETS["rangefit"]
        quantize_model.wrap_linears(self.model, config, rotated=False)
        quantize_model.quantize_weights(self.model, config, device="cpu")
        for _, module in quantize_model.quant_linears(self.model):
            self.assertIsNotNone(module.weight_codes)

    def test_quantize_weights_16_bits_noop(self):
        """With 16-bit weights nothing is quantized."""
        config = quantize_model.QuantConfig(w_bits=16)
        quantize_model.wrap_linears(self.model, config, rotated=False)
        quantize_model.quantize_weights(self.model, config, device="cpu")
        self.assertTrue(
            all(m.weight_codes is None for _, m in quantize_model.quant_linears(self.model))
        )

    def test_pipeline_error_grows_with_fewer_bits(self):
        """The full pipeline is wired correctly: W8A8 stays close to fp16, W4A4 is finite and less
        accurate.

        (The advantage of the RangeFit range needs thousands of Gaussian channels; it is tested on
        the quantizer level in TestActivationQuantizer.)
        """
        expected = reference_logits(self.model, self.ids)
        errors = {}
        for bits in (8, 4):
            model = tiny_llava()
            config = quantize_model.QuantConfig(
                w_bits=bits, a_bits=bits, act_clip=1.0, act_rms=False, act_midrise=False
            )
            quantize_model.quantize_llava(model, config, device="cpu")
            logits = reference_logits(model, self.ids)
            self.assertTrue(bool(torch.isfinite(logits).all()))
            errors[bits] = relative_error(logits, expected)
        self.assertLess(errors[8], 0.15)
        self.assertGreater(errors[4], errors[8])

    def test_save_and_load(self):
        """INT4 codes saved after quantization reproduce the same weights in a freshly rotated
        model."""
        config = quantize_model.PRESETS["rangefit"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w4.pt")
            quantize_model.quantize_llava(self.model, config, device="cpu", save_path=path)
            other = tiny_llava()
            quantize_model.quantize_llava(other, config, device="cpu", load_path=path)
            loaded = quantize_model.load_quantized(other, path)
        self.assertEqual(loaded, config)
        for (_, first), (_, second) in zip(
            quantize_model.quant_linears(self.model), quantize_model.quant_linears(other)
        ):
            self.assertTrue(torch.equal(first.weight.data, second.weight.data))
        self.assertTrue(
            torch.equal(reference_logits(self.model, self.ids), reference_logits(other, self.ids))
        )

    def test_save_requires_codes(self):
        """Saving a wrapped but unquantized model fails."""
        config = quantize_model.PRESETS["rangefit"]
        quantize_model.wrap_linears(self.model, config, rotated=False)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            quantize_model.save_quantized(self.model, config, os.path.join(tmp, "w4.pt"))

    def test_pack_weights(self):
        """pack_weights switches all layers to packed storage without changing the logits."""
        quantize_model.quantize_llava(self.model, quantize_model.PRESETS["rangefit"], device="cpu")
        expected = reference_logits(self.model, self.ids)
        self.assertEqual(quantize_model.pack_weights(self.model, "cpu"), 15)
        self.assertTrue(torch.equal(reference_logits(self.model, self.ids), expected))


class TestLlavaModel(unittest.TestCase):
    """Tests of rangefit.llava_model."""

    def test_config_type(self):
        """LlavaConfig keeps the LLaVA fields on top of the LLaMA configuration."""
        config = tiny_config()
        self.assertEqual(config.model_type, "llava")
        self.assertEqual(config.mm_hidden_size, 24)

    def test_model_structure(self):
        """The model exposes the decoder, the projector and the embedding getters."""
        model = tiny_llava()
        self.assertIsInstance(model.get_model().mm_projector, torch.nn.Linear)
        self.assertIs(model.get_input_embeddings(), model.get_model().embed_tokens)
        self.assertIs(model.get_output_embeddings(), model.lm_head)
        self.assertIsNone(model.get_model().vision_tower)

    def test_vision_encoder(self):
        """The CLIP encoder returns the patch features of the second-to-last layer."""
        encoder = llava_model.CLIPVisionEncoder(_Assets.path("clip"))
        images = torch.randn(2, 3, 32, 32)
        features = encoder(images)
        self.assertEqual(tuple(features.shape), (2, 16, 24))
        hidden = encoder.vision_tower(images, output_hidden_states=True).hidden_states[-2]
        self.assertTrue(torch.allclose(features, hidden[:, 1:]))

    def test_vision_encoder_cls_patch(self):
        """select_feature='cls_patch' keeps the CLS token; unknown values are rejected."""
        encoder = llava_model.CLIPVisionEncoder(_Assets.path("clip"), select_feature="cls_patch")
        self.assertEqual(tuple(encoder(torch.randn(1, 3, 32, 32)).shape), (1, 17, 24))
        with self.assertRaises(ValueError):
            llava_model.CLIPVisionEncoder(_Assets.path("clip"), select_feature="all")

    def test_load_llava(self):
        """load_llava restores the saved weights and attaches the vision tower and the image
        processor."""
        tokenizer, model, processor = llava_model.load_llava(
            _Assets.path("llava"), vision_device="cpu", verbose=False
        )
        reference = tiny_llava(mm_vision_tower=_Assets.path("clip"))
        self.assertTrue(torch.equal(model.lm_head.weight, reference.lm_head.weight))
        self.assertTrue(
            torch.equal(
                model.get_model().mm_projector.weight, reference.get_model().mm_projector.weight
            )
        )
        self.assertEqual(tokenizer.eos_token_id, 2)
        self.assertEqual(processor.crop_size["height"], 32)
        embeds = model.encode_images(torch.randn(1, 3, 32, 32).half())
        self.assertEqual(tuple(embeds.shape), (1, 16, 80))
        self.assertEqual(embeds.dtype, torch.float16)


class TestPrompting(unittest.TestCase):
    """Tests of rangefit.prompting."""

    def test_chat_prompt_text(self):
        """The llava_v1 prompt has the system message, USER and ASSISTANT roles."""
        prompt = prompting.build_chat_prompt("What is 2+2?", has_image=False)
        self.assertEqual(prompt, prompting.SYSTEM_PROMPT + " USER: What is 2+2? ASSISTANT:")

    def test_chat_prompt_image_first(self):
        """For image questions the placeholder is moved in front of the question."""
        prompt = prompting.build_chat_prompt("Which animal?\n<image>", has_image=True)
        self.assertTrue(prompt.endswith("USER: <image>\nWhich animal? ASSISTANT:"))
        self.assertEqual(prompt.count("<image>"), 1)

    def test_tokenize_without_image(self):
        """Without a placeholder the ids equal the plain tokenization."""
        tok = _FakeTokenizer()
        ids = prompting.tokenize_with_image("abc", tok)
        self.assertEqual(ids.tolist(), tok("abc").input_ids)

    def test_tokenize_with_image(self):
        """The placeholder becomes one IMAGE_TOKEN_INDEX entry and BOS appears only once."""
        tok = _FakeTokenizer()
        ids = prompting.tokenize_with_image("ab<image>\ncd", tok).tolist()
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids.count(prompting.IMAGE_TOKEN_INDEX), 1)
        self.assertEqual(ids.count(1), 1)
        self.assertEqual(ids, [1] + tok("ab").input_ids[1:] + [-200] + tok("\ncd").input_ids[1:])

    def test_tokenize_real_tokenizer(self):
        """With a LLaMA (sentencepiece) tokenizer the prompt is split around the image token."""
        tokenizer, _, _ = llava_model.load_llava(
            _Assets.path("llava"), vision_device="cpu", verbose=False
        )
        prompt = prompting.build_chat_prompt("Which figure of speech is used?", has_image=True)
        ids = prompting.tokenize_with_image(prompt, tokenizer)
        self.assertEqual(ids[0].item(), tokenizer.bos_token_id)
        self.assertEqual(int((ids == prompting.IMAGE_TOKEN_INDEX).sum()), 1)


class TestScienceQA(unittest.TestCase):
    """Tests of rangefit.scienceqa."""

    problem = {
        "question": "Which word is a noun?",
        "hint": "Read the  sentence.",
        "choices": ["run", "pan"],
        "answer": 1,
        "image": None,
        "subject": "language science",
        "grade": "grade3",
    }

    def test_format_question_text_only(self):
        """The QCM message lists question, context and options (double spaces collapsed)."""
        text = scienceqa.format_question(self.problem)
        self.assertEqual(
            text, "Which word is a noun?\nContext: Read the sentence.\nOptions: (A) run (B) pan"
        )

    def test_format_question_with_image_and_no_hint(self):
        """Problems without a hint get the context N/A; image problems end with the placeholder."""
        problem = dict(self.problem, hint="", image="image.png")
        text = scienceqa.format_question(problem)
        self.assertIn("Context: N/A", text)
        self.assertTrue(text.endswith("\n<image>"))

    def test_format_question_removes_question_prefix(self):
        """Every 'Question: ' prefix is removed (as in the LLaVA conversion script)."""
        problem = dict(self.problem, question="Question: Which one?")
        self.assertTrue(scienceqa.format_question(problem).startswith("Which one?"))

    def test_load_problems_and_splits(self):
        """problems.json and pid_splits.json are read in the official order."""
        data_dir = _Assets.path("scienceqa")
        self.assertEqual(len(scienceqa.load_problems(data_dir)), 3)
        self.assertEqual(scienceqa.load_split_ids(data_dir, "test"), ["1", "2", "3"])

    def test_split_into_chunks(self):
        """Chunks are contiguous, cover the list and the last one may be shorter."""
        items = list(range(7))
        chunks = [scienceqa.split_into_chunks(items, 3, k) for k in range(3)]
        self.assertEqual(chunks, [[0, 1, 2], [3, 4, 5], [6]])
        with self.assertRaises(ValueError):
            scienceqa.split_into_chunks(items, 3, 3)

    def test_extract_answer(self):
        """The answer letter is parsed from the usual response endings."""
        self.assertEqual(scienceqa.extract_answer("LECTURE: ... ###\nANSWER: B."), "B")
        self.assertEqual(scienceqa.extract_answer("The answer is C."), "C")
        self.assertEqual(scienceqa.extract_answer("ANSWER: A. then ANSWER: D."), "D")
        self.assertEqual(scienceqa.extract_answer("I pick (E)"), "E")
        self.assertIsNone(scienceqa.extract_answer("no idea"))
        self.assertIsNone(scienceqa.extract_answer(""))

    def test_problem_categories(self):
        """Subject, context and grade categories follow the ScienceQA convention."""
        self.assertEqual(scienceqa.problem_categories(self.problem), ["ALL", "LAN", "TXT", "G1-6"])
        problem = dict(
            self.problem, hint="", image="x.png", subject="natural science", grade="grade9"
        )
        self.assertEqual(scienceqa.problem_categories(problem), ["ALL", "NAT", "IMG", "G7-12"])
        problem = dict(self.problem, hint="", subject="social science")
        self.assertEqual(scienceqa.problem_categories(problem), ["ALL", "SOC", "NO", "G1-6"])

    def test_score_predictions(self):
        """Accuracy counts parsed correct answers; invalid and unparsable answers are wrong."""
        problems = scienceqa.load_problems(_Assets.path("scienceqa"))
        records = [
            {"question_id": "1", "text": "ANSWER: B."},
            {"question_id": "2", "text": "ANSWER: E."},
            {"question_id": "3", "text": "nothing"},
        ]
        result = scienceqa.score_predictions(records, problems)
        self.assertEqual((result["n"], result["correct"], result["parse_fail"]), (3, 1, 1))
        self.assertAlmostEqual(result["ALL"], 100 / 3)
        self.assertAlmostEqual(result["LAN"], 100.0)
        self.assertAlmostEqual(result["NAT"], 0.0)
        self.assertIn("ALL=33.33", scienceqa.format_scores(result))
        self.assertIn("correct=1/3", scienceqa.format_scores(result))

    def test_build_samples(self):
        """Samples carry token ids with one image token, the preprocessed image and the shown
        prompt."""
        tokenizer, _, processor = llava_model.load_llava(
            _Assets.path("llava"), vision_device="cpu", verbose=False
        )
        data_dir = _Assets.path("scienceqa")
        problems = scienceqa.load_problems(data_dir)
        samples = scienceqa.build_samples(
            problems, ["1", "2"], tokenizer, processor, os.path.join(data_dir, "images"), "test"
        )
        self.assertIsNone(samples[0]["image"])
        self.assertEqual(int((samples[0]["input_ids"] == prompting.IMAGE_TOKEN_INDEX).sum()), 0)
        self.assertEqual(tuple(samples[1]["image"].shape), (3, 32, 32))
        self.assertEqual(samples[1]["image"].dtype, torch.float16)
        self.assertEqual(int((samples[1]["input_ids"] == prompting.IMAGE_TOKEN_INDEX).sum()), 1)
        self.assertTrue(samples[1]["prompt"].startswith("<image>\nWhich figure"))


def naive_greedy(model, ids, max_new_tokens, eos_token_id=2):
    """Greedy decoding by recomputing the full sequence at every step (reference for the engine)."""
    sequence = ids.clone()
    generated = []
    for _ in range(max_new_tokens):
        token = int(reference_logits(model, sequence[None])[0, -1].argmax())
        generated.append(token)
        if token == eos_token_id:
            break
        sequence = torch.cat([sequence, torch.tensor([token])])
    return generated


class TestEngine(unittest.TestCase):
    """Tests of rangefit.engine (run on the CPU without CUDA graphs)."""

    def setUp(self):
        """Creates a tiny model, a fake tokenizer and three prompts of different lengths."""
        self.model = tiny_llava()
        self.tokenizer = _FakeTokenizer()
        torch.manual_seed(1)
        self.samples = [
            {
                "id": str(i),
                "input_ids": torch.cat([torch.tensor([1]), torch.randint(3, 96, (n,))]),
                "image": None,
            }
            for i, n in enumerate((5, 11, 8))
        ]

    def make_engine(self, **kwargs):
        """Creates a CPU engine for the tiny model."""
        options = {
            "num_slots": 2,
            "max_new_tokens": 6,
            "max_len": 64,
            "use_graph": False,
            "device": "cpu",
        }
        options.update(kwargs)
        return engine.LlavaEngine(self.model, self.tokenizer, **options)

    def test_rotate_half(self):
        """rotate_half maps (x1, x2) to (-x2, x1)."""
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(engine.rotate_half(x).tolist(), [-3.0, -4.0, 1.0, 2.0])

    def test_matches_naive_greedy(self):
        """Continuous batching with a KV cache gives the same greedy outputs as full
        recomputation."""
        results = self.make_engine().run(self.samples, log_every=0)
        for sample in self.samples:
            expected = naive_greedy(self.model, sample["input_ids"], 6)
            if expected[-1] == 2:
                expected = expected[:-1]
            self.assertEqual(results[sample["id"]], self.tokenizer.decode(expected))

    def test_prefill_lengths_and_first_token(self):
        """prefill returns the prompt lengths and the greedy first tokens."""
        lengths, first = self.make_engine(num_slots=3).prefill(self.samples, [0, 1, 2])
        self.assertEqual(lengths, [6, 12, 9])
        for sample, token in zip(self.samples, first):
            self.assertEqual(
                token, int(reference_logits(self.model, sample["input_ids"][None])[0, -1].argmax())
            )

    def test_callback_called_for_every_sample(self):
        """The callback receives every finished sample exactly once."""
        seen = []
        self.make_engine(num_slots=1).run(
            self.samples, callback=lambda i, t: seen.append(i), log_every=1
        )
        self.assertEqual(sorted(seen), ["0", "1", "2"])

    def test_budget_capped_by_max_len(self):
        """Generation stops when the sequence reaches max_len."""
        results = self.make_engine(max_new_tokens=50, max_len=16).run(
            self.samples[1:2], log_every=0
        )
        self.assertLessEqual(len(results["1"].split()), 16 - 12 - 1)

    def test_embed_inserts_image_features(self):
        """The image token is replaced by the projected patch features of the image."""
        _, model, _ = llava_model.load_llava(
            _Assets.path("llava"), vision_device="cpu", verbose=False
        )
        eng = engine.LlavaEngine(
            model, self.tokenizer, num_slots=1, max_len=64, use_graph=False, device="cpu"
        )
        ids = torch.tensor([1, 5, prompting.IMAGE_TOKEN_INDEX, 7, 8])
        image = torch.randn(3, 32, 32).half()
        embeds = eng.embed(
            [{"input_ids": ids, "image": image}, {"input_ids": ids[:2], "image": None}]
        )
        self.assertEqual(tuple(embeds[0].shape), (4 + 16, 80))
        self.assertEqual(tuple(embeds[1].shape), (2, 80))
        expected = model.encode_images(image[None])[0]
        self.assertTrue(torch.equal(embeds[0][2:18], expected))

    def test_prefill_batch_and_bucket(self):
        """Other prefill batch sizes and KV buckets give the same greedy outputs."""
        reference = self.make_engine().run(self.samples, log_every=0)
        other = self.make_engine(prefill_batch=1, bucket=16).run(self.samples, log_every=0)
        self.assertEqual(other, reference)
        with self.assertRaises(ValueError):
            self.make_engine(prefill_batch=0)


class TestDemo(unittest.TestCase):
    """Tests of demo.py."""

    def test_describe(self):
        """describe shows the question, the response and whether the parsed answer is correct."""
        problem = {
            "question": "Which?",
            "hint": "",
            "choices": ["a", "b"],
            "answer": 1,
            "image": None,
        }
        text = demo.describe(problem, "ANSWER: B.")
        self.assertIn("Q: Which?", text)
        self.assertTrue(text.endswith("predicted B, answer B -> correct"))
        self.assertIn("-> wrong", demo.describe(problem, "ANSWER: A."))

    def test_demo_main(self):
        """The demo answers the requested tiny ScienceQA problems on the CPU."""
        argv = [
            "demo.py",
            "--model-path",
            _Assets.path("llava"),
            "--data-dir",
            _Assets.path("scienceqa"),
            "--device",
            "cpu",
            "--no-graph",
            "--max-new-tokens",
            "3",
            "--max-len",
            "256",
            "--ids",
            "1",
            "2",
        ]
        with unittest.mock.patch("sys.argv", argv), unittest.mock.patch("builtins.print") as out:
            demo.main()
        printed = [call.args[0] for call in out.call_args_list if call.args]
        self.assertTrue(any(line.startswith("--- problem 1") for line in printed))
        self.assertTrue(any(line.startswith("--- problem 2") for line in printed))


class TestCompression(unittest.TestCase):
    """Tests of rangefit.compression and report_compression."""

    def setUp(self):
        """Creates a tiny model with wrapped (not yet quantized) linear layers."""
        self.model = tiny_llava()
        quantize_model.wrap_linears(self.model, quantize_model.PRESETS["rangefit"], rotated=True)

    def test_weight_memory_counts(self):
        """Parameter and byte counts follow 4 bits + one fp32 scale per row for INT4 layers, 16 bits
        else."""
        memory = compression.weight_memory(self.model, w_bits=4)
        total = sum(p.numel() for p in self.model.parameters())
        self.assertEqual(memory["params"], total)
        linears = quantize_model.quant_linears(self.model)
        quantized = sum(m.in_features * m.out_features for _, m in linears)
        rows = sum(m.out_features for _, m in linears)
        self.assertEqual(memory["quantized_params"], quantized)
        expected = quantized / 2 + rows * 4 + (total - quantized) * 2
        self.assertAlmostEqual(memory["bytes"], expected)
        self.assertAlmostEqual(memory["fp16_bytes"], total * 2)

    def test_weight_memory_inferred_bits(self):
        """Without explicit bits, layers count as INT4 only after their weights are quantized."""
        before = compression.weight_memory(self.model)
        self.assertEqual(before["quantized_params"], 0)
        quantize_model.quantize_weights(
            self.model, quantize_model.PRESETS["rangefit"], device="cpu"
        )
        after = compression.weight_memory(self.model)
        self.assertGreater(after["quantized_params"], 0)
        self.assertLess(after["bytes"], before["bytes"])

    def test_decode_step_bops(self):
        """INT4 x INT4 layers cost 16 bit operations per MAC instead of 256."""
        bops = compression.decode_step_bops(self.model, context_len=10, w_bits=4)
        linear_macs = sum(
            m.in_features * m.out_features
            for name, m in quantize_model.quant_linears(self.model)
            if name != "mm_projector"
        )
        fixed = (2 * 2 * 10 * 80 + 80 * 96) * 256
        self.assertAlmostEqual(bops["fp16_bops"], linear_macs * 256 + fixed)
        self.assertAlmostEqual(bops["bops"], linear_macs * 16 + fixed)
        self.assertAlmostEqual(bops["ratio"], bops["fp16_bops"] / bops["bops"])

    def test_report_on_meta_model(self):
        """The report script builds the model on the meta device and reports more than 2x
        compression."""
        model = report_compression.build_meta_model(_Assets.path("llava"))
        self.assertEqual(next(model.parameters()).device.type, "meta")
        quantize_model.wrap_linears(model, quantize_model.PRESETS["rangefit"], rotated=True)
        report = report_compression.compression_report(model, 4, context_len=16)
        self.assertGreater(report["quantized_layers_ratio"], 3.0)
        self.assertGreater(report["memory_ratio"], 1.0)
        self.assertGreater(report["bops_ratio"], 2.0)

    def test_report_main(self):
        """The report script prints the memory and BOPs lines; --all-weights compresses more."""
        ratios = []
        for extra in ([], ["--all-weights"]):
            argv = ["report_compression.py", "--model-path", _Assets.path("llava"), *extra]
            with (
                unittest.mock.patch("sys.argv", argv),
                unittest.mock.patch("builtins.print") as out,
            ):
                report_compression.main()
            lines = [call.args[0] for call in out.call_args_list]
            self.assertTrue(lines[2].startswith("weight memory  W4A4"))
            self.assertTrue(lines[-1].startswith("BOPs per decoded token"))
            ratios.append(float(lines[2].split("->")[1].split("x")[0]))
        self.assertGreater(ratios[1], ratios[0])


class TestMain(unittest.TestCase):
    """Tests of the command-line interface in main.py."""

    def test_parser_defaults(self):
        """The default method is RangeFit-Q on the ScienceQA test split."""
        args = main.build_parser().parse_args([])
        self.assertEqual((args.method, args.split, args.num_chunks), ("rangefit", "test", 1))

    def test_resolve_config_presets(self):
        """fp16 has no config; quarot and rangefit map to their presets."""
        parser = main.build_parser()
        self.assertIsNone(main.resolve_config(parser.parse_args(["--method", "fp16"])))
        quarot = main.resolve_config(parser.parse_args(["--method", "quarot"]))
        self.assertEqual((quarot.act_clip, quarot.act_rms), (0.9, False))
        self.assertEqual(
            main.resolve_config(parser.parse_args([])), quantize_model.PRESETS["rangefit"]
        )

    def test_resolve_config_overrides(self):
        """Explicit options override the preset."""
        args = main.build_parser().parse_args(
            [
                "--act-clip",
                "2.3",
                "--act-midrise",
                "0",
                "--no-rotate",
                "--rot-seed",
                "5",
                "--a-bits",
                "8",
            ]
        )
        config = main.resolve_config(args)
        self.assertEqual(
            (config.act_clip, config.act_midrise, config.rotate, config.rot_seed, config.a_bits),
            (2.3, False, False, 5, 8),
        )
        self.assertTrue(config.act_rms)

    def test_read_records(self):
        """read_records returns [] for a missing file and the parsed lines otherwise."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.jsonl")
            self.assertEqual(main.read_records(path), [])
            with open(path, "w", encoding="utf-8") as file:
                file.write(
                    '{"question_id": "1", "text": "a"}\n\n{"question_id": "2", "text": "b"}\n'
                )
            self.assertEqual([r["question_id"] for r in main.read_records(path)], ["1", "2"])

    def test_end_to_end_cpu(self):
        """Quantize the tiny checkpoint, answer the tiny ScienceQA test split and resume without
        rework."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.jsonl")
            state = os.path.join(tmp, "w4.pt")
            argv = [
                "main.py",
                "--model-path",
                _Assets.path("llava"),
                "--data-dir",
                _Assets.path("scienceqa"),
                "--out",
                out,
                "--device",
                "cpu",
                "--no-graph",
                "--slots",
                "2",
                "--max-new-tokens",
                "4",
                "--max-len",
                "256",
                "--save-quantized",
                state,
            ]
            with unittest.mock.patch("sys.argv", argv):
                main.main()
            records = main.read_records(out)
            self.assertEqual(sorted(r["question_id"] for r in records), ["1", "2", "3"])
            self.assertTrue(all(r["method"] == "rangefit" for r in records))
            self.assertTrue(os.path.exists(state))
            argv[-2:] = ["--load-quantized", state]
            with unittest.mock.patch("sys.argv", argv):
                main.main()
            self.assertEqual(len(main.read_records(out)), 3)

    def test_out_required(self):
        """Evaluation without --out is rejected."""
        with (
            unittest.mock.patch("sys.argv", ["main.py", "--method", "fp16"]),
            self.assertRaises(SystemExit),
        ):
            main.main()


def _write_jsonl(path, records):
    """Writes records as one JSON object per line (test helper)."""
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


class TestScoringScripts(unittest.TestCase):
    """Tests of score_results.py and verify_targets.py."""

    def setUp(self):
        """Writes two chunk files in a temporary directory (question 2 answered twice)."""
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.files = [os.path.join(self.tmp.name, f"c{i}.jsonl") for i in range(2)]
        _write_jsonl(
            self.files[0],
            [
                {"question_id": "1", "text": "ANSWER: B."},
                {"question_id": "2", "text": "ANSWER: A."},
            ],
        )
        _write_jsonl(
            self.files[1],
            [
                {"question_id": "2", "text": "ANSWER: B."},
                {"question_id": "3", "text": "ANSWER: B."},
            ],
        )

    def tearDown(self):
        """Removes the temporary directory."""
        self.tmp.cleanup()

    def test_merge_records(self):
        """Merging keeps one record per question and the later answer wins."""
        records = score_results.merge_records(self.files)
        self.assertEqual(len(records), 3)
        self.assertEqual({r["question_id"]: r["text"] for r in records}["2"], "ANSWER: B.")

    def test_score_results_main(self):
        """score_results.py prints the merged accuracy."""
        argv = ["score_results.py", *self.files, "--data-dir", _Assets.path("scienceqa")]
        with unittest.mock.patch("sys.argv", argv), unittest.mock.patch("builtins.print") as out:
            score_results.main()
        self.assertIn("ALL=100.00", out.call_args_list[-1].args[0])

    def test_check_accuracy(self):
        """check_accuracy passes at or above the target and fails below it or on missing
        questions."""
        result = {"ALL": 81.99, "n": 4241, "correct": 3477}
        self.assertTrue(verify_targets.check_accuracy(result)[0])
        self.assertFalse(verify_targets.check_accuracy(dict(result, ALL=81.49))[0])
        passed, messages = verify_targets.check_accuracy(dict(result, n=4000))
        self.assertFalse(passed)
        self.assertTrue(messages[0].startswith("FAIL"))

    def test_verify_targets_main(self):
        """verify_targets.py exits normally when the target is met and with status 1 otherwise."""
        base = [
            "verify_targets.py",
            *self.files,
            "--data-dir",
            _Assets.path("scienceqa"),
            "--expect",
            "3",
        ]
        with unittest.mock.patch("sys.argv", base), unittest.mock.patch("builtins.print"):
            verify_targets.main()
        with (
            unittest.mock.patch("sys.argv", base[:2] + base[3:]),
            unittest.mock.patch("builtins.print"),
            self.assertRaises(SystemExit),
        ):
            verify_targets.main()


class TestQuantEmbedding(unittest.TestCase):
    """Tests of rangefit.qlinear.QuantEmbedding."""

    def setUp(self):
        """Creates an fp16 embedding table and a batch of token ids."""
        torch.manual_seed(0)
        self.embedding = torch.nn.Embedding(50, 32).half()
        self.ids = torch.randint(0, 50, (3, 7))

    def test_unquantized_lookup(self):
        """Before quantization the lookup equals nn.Embedding."""
        module = qlinear.QuantEmbedding(self.embedding)
        self.assertTrue(torch.equal(module(self.ids), self.embedding(self.ids)))

    def test_quantized_lookup(self):
        """After quantization the rows equal the RTN-quantized table."""
        module = qlinear.QuantEmbedding(self.embedding)
        module.quantize_weight(4, "cpu")
        expected, _ = quantizer.quantize_weight_rtn(self.embedding.weight.data, 4)
        self.assertTrue(torch.equal(module(self.ids), expected[self.ids]))

    def test_packed_lookup(self):
        """Packed storage dequantizes exactly the requested rows."""
        module = qlinear.QuantEmbedding(self.embedding)
        module.quantize_weight(4, "cpu")
        before = module(self.ids)
        module.to_packed("cpu")
        self.assertIsNone(module.weight)
        self.assertTrue(torch.equal(module(self.ids), before))
        self.assertEqual(tuple(module(self.ids[0]).shape), (7, 32))

    def test_load_codes_and_errors(self):
        """Codes can be transferred to a fresh table; packing without codes fails."""
        source = qlinear.QuantEmbedding(self.embedding)
        source.quantize_weight(4, "cpu")
        target = qlinear.QuantEmbedding(torch.nn.Embedding(50, 32).half())
        target.load_weight_codes(source.weight_codes)
        self.assertTrue(torch.equal(target.weight.data, source.weight.data))
        with self.assertRaises(RuntimeError):
            qlinear.QuantEmbedding(self.embedding).to_packed("cpu")
        self.assertIn("num_embeddings=50", source.extra_repr())


class TestAllWeights(unittest.TestCase):
    """Tests of the all_weights option (INT4 weights for CLIP, embeddings and lm_head)."""

    def setUp(self):
        """Loads the tiny checkpoint with its CLIP vision tower."""
        _, self.model, _ = llava_model.load_llava(
            _Assets.path("llava"), vision_device="cpu", verbose=False
        )
        self.config = dataclasses.replace(quantize_model.PRESETS["rangefit"], all_weights=True)
        self.ids = torch.randint(3, 96, (2, 9))

    def test_wrap_all_weights(self):
        """lm_head, embeddings and the 2 x 6 CLIP linears are wrapped for weight-only INT4."""
        quantize_model.wrap_linears(self.model, self.config, rotated=True)
        names = [name for name, _ in quantize_model.quant_linears(self.model)]
        self.assertEqual(len(names), 15 + 1 + 12)
        self.assertIn("lm_head", names)
        self.assertIn("vision.layers.1.mlp.fc2", names)
        self.assertFalse(self.model.lm_head.act_quantizer.enabled)
        modules = dict(quantize_model.quant_modules(self.model))
        self.assertIsInstance(modules["embed_tokens"], qlinear.QuantEmbedding)

    def test_vision_layers_without_tower(self):
        """A model without vision tower has no vision layers."""
        self.assertEqual(quantize_model.vision_layers(tiny_llava()), [])

    def test_pipeline_save_load_pack(self):
        """The all-weights model can be saved, reloaded and packed without changing its outputs."""
        images = torch.randn(1, 3, 32, 32).half()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w4.pt")
            quantize_model.quantize_llava(self.model, self.config, device="cpu", save_path=path)
            logits = reference_logits(self.model, self.ids)
            features = self.model.encode_images(images)
            _, other, _ = llava_model.load_llava(
                _Assets.path("llava"), vision_device="cpu", verbose=False
            )
            quantize_model.quantize_llava(other, self.config, device="cpu", load_path=path)
        self.assertEqual(quantize_model.pack_weights(other, "cpu"), 15 + 1 + 12 + 1)
        self.assertTrue(torch.equal(reference_logits(other, self.ids), logits))
        self.assertTrue(torch.equal(other.encode_images(images), features))

    def test_compression_all_weights(self):
        """With all weights in INT4 the whole model shrinks by more than 3.5x."""
        quantize_model.wrap_linears(self.model, self.config, rotated=True)
        memory = compression.weight_memory(self.model, w_bits=4)
        embed = self.model.get_model().embed_tokens
        self.assertGreaterEqual(memory["quantized_params"], embed.num_embeddings * 80)
        self.assertGreater(memory["fp16_bytes"] / memory["bytes"], 3.0)
        bops = compression.decode_step_bops(self.model, context_len=8, w_bits=4)
        head_fp16 = 80 * 96 * 256
        head_w4a16 = 80 * 96 * 64
        plain = tiny_llava()
        quantize_model.wrap_linears(plain, quantize_model.PRESETS["rangefit"], rotated=True)
        bops_plain = compression.decode_step_bops(plain, context_len=8, w_bits=4)
        self.assertAlmostEqual(bops_plain["bops"] - bops["bops"], head_fp16 - head_w4a16)

    def test_cli_flag(self):
        """--all-weights sets QuantConfig.all_weights."""
        args = main.build_parser().parse_args(["--all-weights"])
        self.assertTrue(main.resolve_config(args).all_weights)
        self.assertFalse(main.resolve_config(main.build_parser().parse_args([])).all_weights)


class TestScaleRefit(unittest.TestCase):
    """Tests of rangefit.scale_refit (output-fitted INT4 weight scales)."""

    def setUp(self):
        """Loads the tiny checkpoint, its tokenizer and the tiny ScienceQA data."""
        torch.manual_seed(0)
        self.tokenizer, self.model, self.processor = llava_model.load_llava(
            _Assets.path("llava"), vision_device="cpu", verbose=False
        )
        self.data_dir = _Assets.path("scienceqa")
        self.problems = scienceqa.load_problems(self.data_dir)
        self.config = dataclasses.replace(quantize_model.PRESETS["rangefit"], all_weights=True)

    def calibration(self, count=3):
        """Builds `count` calibration samples from the tiny test split."""
        return scale_refit.build_calibration(
            self.problems,
            ["1", "2", "3"],
            self.tokenizer,
            self.processor,
            os.path.join(self.data_dir, "images"),
            "test",
            count,
        )

    def test_answer_text(self):
        """The reference response ends with "The answer is X." and has no double spaces."""
        problem = {"lecture": "A  lecture.", "solution": "So it is.", "answer": 2}
        self.assertEqual(scale_refit.answer_text(problem), "A lecture. So it is. The answer is C.")

    def test_build_calibration(self):
        """Half of the samples have an image; the answer follows the prompt."""
        samples = self.calibration(3)
        self.assertEqual(len(samples), 3)
        self.assertEqual(sum(s["image"] is not None for s in samples), 1)
        for sample in samples:
            self.assertGreater(len(sample["input_ids"]), sample["n_prompt"])
            self.assertEqual(int(sample["input_ids"][-1]), self.tokenizer.eos_token_id)

    def test_scaled_linear_gradient(self):
        """The custom backward gives the same input and scale gradients as plain autograd."""
        linear = torch.nn.Linear(16, 6).half()
        module = qlinear.QuantLinear(linear)
        module.quantize_weight(4, "cpu")
        codes = module.weight_codes
        module.to_packed("cpu")
        module.log_scale = torch.nn.Parameter(torch.randn(6) * 0.1)
        x = torch.randn(5, 16, requires_grad=True)
        module(x.half()).float().pow(2).sum().backward()
        log_scale = module.log_scale.detach().clone().requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)
        scale = codes["scale"].reshape(-1) * torch.exp(log_scale)
        weight = quantizer.unpack_int4(codes["packed"], torch.ones(6, 1), torch.float32)
        out = torch.nn.functional.linear(
            x_ref.half().float(), weight * scale[:, None], linear.bias.float()
        )
        out.pow(2).sum().backward()
        self.assertLess(relative_error(module.log_scale.grad, log_scale.grad), 2e-2)

    def test_zero_correction_is_identity(self):
        """With all corrections at zero the training path reproduces the inference output."""
        module = qlinear.QuantLinear(
            torch.nn.Linear(16, 6).half(), quantizer.ActQuantizer(4, 2.6, True, True)
        )
        module.quantize_weight(4, "cpu")
        module.to_packed("cpu")
        x = torch.randn(3, 16).half()
        expected = module(x)
        module.log_scale = torch.nn.Parameter(torch.zeros(6))
        self.assertTrue(torch.equal(module(x), expected))

    def test_straight_through_activation(self):
        """The 4-bit activation quantizer passes the gradient through unchanged."""
        x = torch.randn(4, 32, requires_grad=True)
        out = quantizer.ActQuantizer(4, 2.6, True, True)(x)
        out.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
        self.assertFalse(torch.equal(out.detach(), x.detach()))

    def test_topk_kl(self):
        """The top-K KL is zero for identical distributions and positive otherwise."""
        logits = torch.randn(7, 50)
        values, index = torch.log_softmax(logits, -1).topk(8, -1)
        self.assertLess(scale_refit.topk_kl(logits, values, index).abs().max().item(), 1e-5)
        other = logits + torch.randn(7, 50)
        self.assertTrue(bool((scale_refit.topk_kl(other, values, index) > 0).all()))

    def test_answer_logits_match_reference(self):
        """The training forward matches the Hugging Face forward on a text-only sample."""
        sample = [s for s in self.calibration(3) if s["image"] is None][0]
        logits = scale_refit.answer_logits(self.model, sample, "cpu")
        reference = reference_logits(self.model, sample["input_ids"][None])[0]
        start = sample["n_prompt"] - 1
        self.assertLess(relative_error(logits, reference[start:-1]), 1e-2)
        self.assertEqual(logits.shape[0], len(sample["input_ids"]) - sample["n_prompt"])

    def test_refit_reduces_kl_and_saves(self):
        """The refit lowers the KL to the teacher and the saved model reproduces it exactly."""
        samples = self.calibration(3)
        targets = scale_refit.teacher_targets(self.model, samples, "cpu", top_k=8)
        quantize_model.quantize_llava(self.model, self.config, device="cpu")
        quantize_model.pack_weights(self.model, "cpu")
        before = scale_refit.mean_kl(self.model, samples, targets, "cpu")
        history = scale_refit.refit_scales(
            self.model, samples, targets, epochs=8, lr=2e-2, device="cpu", log=lambda _: None
        )
        after = scale_refit.mean_kl(self.model, samples, targets, "cpu")
        self.assertEqual(len(history), 8)
        self.assertLess(after, before)
        for _, module in quantize_model.quant_linears(self.model):
            self.assertIsNone(module.log_scale)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "refit.pt")
            quantize_model.save_quantized(
                self.model, self.config, path, norms=scale_refit.refitted_norms(self.model)
            )
            _, other, _ = llava_model.load_llava(
                _Assets.path("llava"), vision_device="cpu", verbose=False
            )
            quantize_model.quantize_llava(other, self.config, device="cpu", load_path=path)
        quantize_model.pack_weights(other, "cpu")
        self.assertAlmostEqual(scale_refit.mean_kl(other, samples, targets, "cpu"), after, places=4)


if __name__ == "__main__":
    unittest.main()
