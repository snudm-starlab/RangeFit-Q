# RangeFit-Q

This project is a PyTorch implementation of **RangeFit-Q** (Distribution-Fitted Ranges for Accurate W4A4
Quantization of Vision-Language Models).
RangeFit-Q stores every weight of a vision-language model (VLM) in 4 bits and quantizes the activations of
the linear layers to 4 bits as well, so that every linear layer of the language model can run as an
INT4 x INT4 matrix multiplication.

![Overview of RangeFit-Q](./fig/rangefit.png)

## Overview

Rotation-based W4A4 quantization (e.g. QuaRot) multiplies the activations by a Hadamard matrix, which
spreads outlier channels over all channels and makes the entries of every token close to a zero-mean
Gaussian.  The 4-bit range of each token, however, is still set from the token maximum.  For a Gaussian
token with n = 5120 channels the maximum is about 3.9 standard deviations, while 99% of the values lie
within 2.6 standard deviations, so most of the 16 levels are spent on values that almost never occur.
The weight ranges, in turn, are chosen layer by layer, so the errors of the 4-bit weights and activations
add up through the model, all the more when the CLIP vision tower, the embeddings and the lm_head are
stored in 4 bits as well.

RangeFit-Q fits every quantization range to a distribution, with two ideas (figure (b) and (c)):

* **Idea 1: activation range fitted to the rotated token.**
  * *Range from the RMS.* The range of token t is a_t = min(2.6 * RMS(x_t), max |x_t|).  The RMS is an
    efficient estimate of the standard deviation of the rotated token, and 2.6 sigma is close to the
    error-optimal 4-bit range of a Gaussian (clipping error vs. rounding error).
  * *16-level midrise grid.* The levels are (k + 1/2) * a_t / 7.5 for k = -8, ..., 7, so all 16 codes are
    used symmetrically (no level is wasted at zero) and the grid spacing drops from 0.50 sigma to
    0.35 sigma.
* **Idea 2: weight range fitted to the FP16 output.** The INT4 weight codes are kept fixed and only the
  per-channel weight scales and the RMSNorm gains are refitted, so that the next-token distribution of the
  4-bit model matches the FP16 model (top-32 KL divergence on 256 ScienceQA training answers, one epoch, about 5
  minutes on one GPU).  The corrections are folded into the stored scales: the model size and the
  inference cost do not change.

The activation range is computed per token at run time from the token itself and the weights keep one
scale per output channel, so every linear layer still runs as a standard INT4 GEMM with one scale per
token and one per channel.

## Results

LLaVA-v1.3-13B fine-tuned on ScienceQA ([liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3](https://huggingface.co/liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3)),
ScienceQA test split (4,241 questions), greedy decoding.

| Method | Bits (W/A) | INT4 weights | Integer GEMM | ScienceQA accuracy (%) |
|---|---|---|---|---|
| FP16 | 16/16 | - | - | 91.09 |
| Q-VLM (NeurIPS 2024, reported) | 4/4 | LLM + projector | no (per-channel activation scales) | 80.78 |
| QuaRot (Hadamard rotation, RTN weights) | 4/4 | all weights | yes | 78.05 |
| **RangeFit-Q (ours)** | 4/4 | all weights | yes | **83.54** |

Every weight of RangeFit-Q is stored in INT4: the linear layers of the LLM and the multimodal projector are
quantized to W4A4, and the linear layers of the CLIP vision tower, the token embeddings and the lm_head
to W4 (16-bit activations).  The KV cache stays in FP16.  QuaRot is measured with the same code and the
same INT4 scope.

| Ablation (all weights in INT4) | KL to FP16 (held out) | ScienceQA accuracy (%) |
|---|---|---|
| QuaRot (range 0.9 x max) | 0.0940 | 78.05 |
| + Idea 1: RMS range and 16-level midrise grid | 0.0879 | 80.08 |
| + Idea 2: output-fitted weight ranges (RangeFit-Q) | 0.0280 | 83.54 |

| Compression (RangeFit-Q vs. FP16) | FP16 | RangeFit-Q |
|---|---|---|
| Parameters (16-bit equivalent) | 13.32 B | 3.33 B (4.00x) |
| Weight memory, whole model (incl. FP32 scales) | 26.65 GB | 6.67 GB (3.99x) |
| Bit operations per generated token (context 512) | 3,344 G | 267 G (12.5x) |

## Prerequisites

Our implementation is based on PyTorch, Transformers and Triton.

- Python 3.10
- PyTorch 2.9.1 (CUDA 12.8)
- Transformers 4.31.0
- Triton 3.5.1

We include `requirements.txt`, which contains all the packages used for the experiments.
We checked the dependencies on a workstation with an NVIDIA A100 80GB GPU (CUDA 12.8).
The quantized 13B model needs about 8 GB of GPU memory for the weights plus the KV cache
(about 20 GB in total with the default batch of concurrent sequences); the scale refit holds the FP16
model on the GPU once (about 28 GB).

Install the required packages with the following code:

```shell
pip install -r requirements.txt
```

## Usage

### Data

Download the ScienceQA questions and the train and test images into `data/scienceqa`
(the train images are used by the scale refit):

```shell
bash scripts/download_scienceqa.sh
```

The LLaVA checkpoint and the CLIP vision tower are downloaded from the Hugging Face Hub at the first run.

### Quantization

Quantize every weight of LLaVA to INT4 with RangeFit-Q and refit the weight scales (GPU 0); the INT4
model is written to `checkpoints/rangefit_q.pt`:

```shell
bash scripts/refit_scales.sh 0
```

### Evaluation

Evaluate RangeFit-Q on the ScienceQA test split (GPU 0):

```shell
bash scripts/eval_scienceqa.sh rangefit_q 0
```

The other methods are `fp16`, `quarot` and `rangefit` (RangeFit range without the scale refit; add
`--all-weights` to store every weight in INT4).  The test split can be divided into chunks that run on
different GPUs, and the results are merged afterwards:

```shell
bash scripts/eval_scienceqa.sh rangefit_q 0 2 0
bash scripts/eval_scienceqa.sh rangefit_q 1 2 1
cd src && python score_results.py ../results/rangefit_q_test.c0.jsonl ../results/rangefit_q_test.c1.jsonl
```

Check the merged result against the target accuracy (81.5%):

```shell
bash scripts/verify_targets.sh rangefit_q
```

`src/main.py` and `src/refit.py` expose all options (e.g. `--act-clip`, `--act-midrise`, `--all-weights`,
`--save-quantized`, `--load-quantized`, `--samples`, `--epochs`); run them with `--help` in `src/`.
Adding `--slots 1` to `main.py` evaluates one question at a time and prints the peak GPU memory of that
setting.

### Demo

Answer a few ScienceQA test questions with the quantized model and print the responses:

```shell
cd src && python demo.py --method rangefit --all-weights --load-quantized ../checkpoints/rangefit_q.pt \
    --data-dir ../data/scienceqa --ids 5 14
```

### Compression

Print the parameters, the weight memory and the bit operations (BOPs) of the FP16 and the RangeFit-Q
model:

```shell
bash scripts/report_compression.sh
```

### Unit tests

```shell
bash scripts/run_unittest.sh
```

## Code Description

This repository is written based on the model definition of **LLaVA** (NeurIPS 2023)
\[[Github](https://github.com/haotian-liu/LLaVA)\] and the rotation scheme of **QuaRot** (NeurIPS 2024)
\[[Github](https://github.com/spcl/QuaRot)\].
Here is an overview of our codes.

``` Unicode
vlm_compression/
├── scripts/
│   ├── download_scienceqa.sh     # downloads the ScienceQA benchmark
│   ├── refit_scales.sh           # RangeFit-Q quantization with the scale refit
│   ├── eval_scienceqa.sh         # quantization + ScienceQA evaluation
│   ├── report_compression.sh     # memory / BOPs of FP16 vs. W4A4
│   ├── run_unittest.sh           # unit tests
│   └── verify_targets.sh         # checks the target accuracy
├── src/
│   ├── rangefit/
│   │   ├── hadamard.py           # Hadamard matrices and fast transforms
│   │   ├── rotation.py           # rotations fused into the LLaVA weights
│   │   ├── quantizer.py          # weight / activation quantizers (RangeFit range)
│   │   ├── triton_kernels.py     # fused GPU kernels
│   │   ├── qlinear.py            # quantized linear layer and embedding table
│   │   ├── quantize_model.py     # W4A4 pipeline (rotate, wrap, quantize, save/load)
│   │   ├── scale_refit.py        # output-fitted weight scales (KL to the FP16 model)
│   │   ├── llava_model.py        # LLaVA model definition and loading
│   │   ├── prompting.py          # LLaVA chat prompt and tokenization
│   │   ├── scienceqa.py          # ScienceQA data and scoring
│   │   ├── engine.py             # batched greedy decoding engine
│   │   └── compression.py        # memory and BOPs accounting
│   ├── main.py                   # quantization + evaluation entry point
│   ├── refit.py                  # quantization + scale refit entry point
│   ├── demo.py                   # answers single ScienceQA questions
│   ├── score_results.py          # merges and scores chunked results
│   ├── verify_targets.py         # checks the target accuracy
│   ├── report_compression.py     # compression report
│   └── unit_test.py              # unit tests
├── fig/                          # figures of the README
├── .pylintrc                     # pylint configuration
├── LICENSE                       # license for the use of the code
├── README.md                     # readme file
├── requirements.txt              # required packages
└── requirements-dev.txt          # development tools (pylint, black)
```

## License

This project is released under the Apache License 2.0 (see `LICENSE`).

## Contact

- Hyunwoo Yang, Seoul National University
- U Kang (ukang@snu.ac.kr), Seoul National University
