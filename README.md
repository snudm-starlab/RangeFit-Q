# RangeFit-Q

This project is a PyTorch implementation of **RangeFit-Q** (Distribution-Fitted Activation Ranges for
Accurate W4A4 Quantization of Vision-Language Models).
RangeFit-Q quantizes both the weights and the activations of a vision-language model (VLM) to 4 bits,
so that every linear layer can run as an INT4 x INT4 matrix multiplication.

![Overview of RangeFit-Q](./fig/rangefit.png)

## Overview

Rotation-based W4A4 quantization (e.g. QuaRot) multiplies the activations by a Hadamard matrix, which
spreads outlier channels over all channels and makes the entries of every token close to a zero-mean
Gaussian.  The 4-bit range of each token, however, is still set from the token maximum.  For a Gaussian
token with n = 5120 channels the maximum is about 3.9 standard deviations, while 99% of the values lie
within 2.6 standard deviations, so most of the 16 levels are spent on values that almost never occur.

RangeFit-Q fits the range to the rotated distribution:

* **Range from the RMS.** The range of token t is a_t = min(2.6 * RMS(x_t), max |x_t|).  The RMS is an
  efficient estimate of the standard deviation of the rotated token, and 2.6 sigma is close to the
  error-optimal 4-bit range of a Gaussian (clipping error vs. rounding error).
* **16-level midrise grid.** The levels are (k + 1/2) * a_t / 7.5 for k = -8, ..., 7, so all 16 codes are
  used symmetrically (no level is wasted at zero) and the grid spacing drops from 0.50 sigma to 0.35 sigma.

The range is computed per token at run time from the token itself, so the quantized activations still feed
a standard INT4 GEMM with one scale per token.  The weights use symmetric per-channel INT4 round-to-nearest
quantization (with a clipping search); no calibration data and no training are needed.

## Results

LLaVA-v1.3-13B fine-tuned on ScienceQA ([liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3](https://huggingface.co/liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3)),
ScienceQA test split (4,241 questions), greedy decoding.

| Method | Bits (W/A) | Integer GEMM | ScienceQA accuracy (%) |
|---|---|---|---|
| FP16 | 16/16 | - | 91.09 |
| Q-VLM (NeurIPS 2024, reported) | 4/4 | no (per-channel activation scales) | 80.78 |
| QuaRot (Hadamard rotation, RTN weights) | 4/4 | yes | 78.19 |
| **RangeFit-Q (ours)** | 4/4 | yes | **81.89** |
| RangeFit-Q `--all-weights` | 4/4 | yes | 80.08 |

The linear layers of the LLM and the multimodal projector are quantized (W4A4); the CLIP vision tower,
the embeddings, the lm_head and the KV cache stay in FP16.  With `--all-weights` the weights of the CLIP
vision tower, the embeddings and the lm_head are stored in INT4 as well (weight-only).

| Compression (W4A4 vs. FP16) | FP16 | RangeFit-Q | RangeFit-Q `--all-weights` |
|---|---|---|---|
| Weight memory, whole model | 26.65 GB | 7.62 GB (3.50x) | 6.67 GB (3.99x) |
| Weight memory, quantized linear layers | 25.39 GB | 6.36 GB (3.99x) | - |
| Bit operations per generated token (context 512) | 3,344 G | 299 G (11.2x) | 267 G (12.5x) |

The weight memory includes one FP32 scale per output channel.

## Prerequisites

Our implementation is based on PyTorch, Transformers and Triton.

- Python 3.10
- PyTorch 2.9.1 (CUDA 12.8)
- Transformers 4.31.0
- Triton 3.5.1

We include `requirements.txt`, which contains all the packages used for the experiments.
We checked the dependencies on a workstation with an NVIDIA A100 80GB GPU (CUDA 12.8).
The quantized 13B model needs about 9 GB of GPU memory for the weights plus the KV cache
(about 20 GB in total with the default batch of concurrent sequences).

Install the required packages with the following code:

```shell
pip install -r requirements.txt
```

## Usage

### Data

Download the ScienceQA questions and test images into `data/scienceqa`:

```shell
bash scripts/download_scienceqa.sh
```

The LLaVA checkpoint and the CLIP vision tower are downloaded from the Hugging Face Hub at the first run.

### Evaluation

Quantize LLaVA with RangeFit-Q and evaluate it on the ScienceQA test split (GPU 0):

```shell
bash scripts/eval_scienceqa.sh rangefit 0
```

The other methods are `fp16` and `quarot`.  The test split can be divided into chunks that run on
different GPUs, and the results are merged afterwards:

```shell
bash scripts/eval_scienceqa.sh rangefit 0 2 0
bash scripts/eval_scienceqa.sh rangefit 1 2 1
cd src && python score_results.py ../results/rangefit_test.c0.jsonl ../results/rangefit_test.c1.jsonl
```

Check the merged result against the target accuracy (81.5%):

```shell
bash scripts/verify_targets.sh rangefit
```

`src/main.py` exposes all options (e.g. `--act-clip`, `--act-midrise`, `--all-weights`,
`--save-quantized`, `--load-quantized`); run `python main.py --help` in `src/`.
Adding `--slots 1` evaluates one question at a time and prints the peak GPU memory of that setting.

### Demo

Answer a few ScienceQA test questions with the quantized model and print the responses:

```shell
cd src && python demo.py --method rangefit --data-dir ../data/scienceqa --ids 5 14
```

### Compression

Print the weight memory and the bit operations (BOPs) of the FP16 and the W4A4 model:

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
│   │   ├── llava_model.py        # LLaVA model definition and loading
│   │   ├── prompting.py          # LLaVA chat prompt and tokenization
│   │   ├── scienceqa.py          # ScienceQA data and scoring
│   │   ├── engine.py             # batched greedy decoding engine
│   │   └── compression.py        # memory and BOPs accounting
│   ├── main.py                   # quantization + evaluation entry point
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
