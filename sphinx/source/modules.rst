Quantization
============

The LLaVA language-model linear layers and multimodal projector use W4A4.
The CLIP linear layers, token embeddings, and language-model head use
weight-only INT4 quantization with FP16 activations in the refitted
checkpoint. The KV cache stays in FP16.

Pipeline and checkpoints
------------------------

.. py:module:: rangefit.quantize_model

.. autoclass:: rangefit.quantize_model.QuantConfig

.. autofunction:: rangefit.quantize_model.quantize_llava

.. autofunction:: rangefit.quantize_model.save_quantized

.. autofunction:: rangefit.quantize_model.load_quantized

Hadamard rotation
-----------------

.. py:module:: rangefit.rotation

.. autofunction:: rangefit.rotation.rotate_model

.. py:module:: rangefit.hadamard

.. autofunction:: rangefit.hadamard.hadamard_transform

.. autoclass:: rangefit.hadamard.OnlineHadamard

Ranges and packed weights
-------------------------

.. py:module:: rangefit.quantizer

For each rotated token ``x``, RangeFit uses
``a = min(2.6 * RMS(x), max(abs(x)))``. Its 16-level midrise grid uses
``(k + 0.5) * a / 7.5`` for integer ``k`` from -8 through 7. The
outer levels are ``-a`` and ``a``.

.. py:function:: token_range(x, clip, use_rms)

   Compute the quantization range of each token from its maximum absolute
   value or its RMS.

   :param x: Float32 activations with channels in the final dimension.
   :param clip: Maximum-based clipping ratio or RMS multiplier.
   :param use_rms: Choose the RangeFit RMS-based range.
   :return: One range per token, with the final dimension kept.

.. autofunction:: rangefit.quantizer.fake_quantize_activation

.. autoclass:: rangefit.quantizer.ActQuantizer

.. autofunction:: rangefit.quantizer.pack_int4

.. autofunction:: rangefit.quantizer.unpack_int4

Packed linear layers and embeddings
-----------------------------------

.. py:module:: rangefit.qlinear

The linear layers fake-quantize their inputs and dequantize the packed
weights into FP16 before calling PyTorch's linear operation. Triton
accelerates activation fake quantization and weight dequantization on CUDA.

.. autoclass:: rangefit.qlinear.QuantLinear

.. autoclass:: rangefit.qlinear.QuantEmbedding

.. py:module:: rangefit.triton_kernels

.. autofunction:: rangefit.triton_kernels.fake_quantize_activation_triton

.. autofunction:: rangefit.triton_kernels.dequantize_int4_triton

Scale refit
-----------

.. py:module:: rangefit.scale_refit

The default refit uses 256 answers from the ScienceQA training split
and reports KL divergence on 32 additional answers from that split.
At each answer position, the loss uses the FP16 teacher's top 32
next-token probabilities and combines the remaining probability mass
into one outcome. The INT4 codes stay fixed while the per-channel
scales and RMSNorm gains are fitted.

.. autofunction:: rangefit.scale_refit.teacher_targets

.. autofunction:: rangefit.scale_refit.topk_kl

.. autofunction:: rangefit.scale_refit.refit_scales
