# Changelog

## 1.0.0

- RangeFit-Q W4A4 quantization of LLaVA-v1.3-13B (rotation, RangeFit range, midrise grid)
- ScienceQA evaluation with a continuous-batching greedy decoder
- Optional INT4 storage of CLIP, embeddings and lm_head (--all-weights)
- Compression report (weight memory, bit operations) and target verification scripts
- Unit tests for all modules (CPU; Triton kernels on GPU)

See `README.md` for usage.
