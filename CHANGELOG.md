# Changelog

## 1.1.0

- Output-fitted weight ranges: INT4 weight scales and RMSNorm gains refitted to the FP16 output
  distribution (top-32 KL on 256 ScienceQA training answers), folded into the stored scales
- RangeFit-Q stores every weight in INT4 (CLIP, embeddings and lm_head included): 4.00x fewer parameter
  bits, 12.5x fewer bit operations per generated token
- `refit.py`, `scripts/refit_scales.sh` and the `rangefit_q` evaluation method
- Straight-through activation quantizer and trainable scales on packed INT4 codes

## 1.0.0

- RangeFit-Q W4A4 quantization of LLaVA-v1.3-13B (rotation, RangeFit range, midrise grid)
- ScienceQA evaluation with a continuous-batching greedy decoder
- Optional INT4 storage of CLIP, embeddings and lm_head (--all-weights)
- Compression report (weight memory, bit operations) and target verification scripts
- Unit tests for all modules (CPU; Triton kernels on GPU)

See `README.md` for usage.
