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

refit.py
    - Quantizes LLaVA with RangeFit-Q and refits the INT4 weight scales to the FP16 output
      distribution (output-fitted weight ranges); saves the INT4 model for main.py --load-quantized

Example:
    python refit.py --data-dir ../data/scienceqa --all-weights --out ../results/rangefit_q.pt
"""

import argparse
import dataclasses
import os
import time

import torch

from rangefit import scienceqa
from rangefit.llava_model import load_llava
from rangefit.quantize_model import PRESETS, pack_weights, quantize_llava, save_quantized
from rangefit.scale_refit import (
    build_calibration,
    mean_kl,
    refit_scales,
    refitted_norms,
    teacher_targets,
)

DEFAULT_MODEL = "liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3"


def build_parser():
    """Builds the command-line parser.

    :return: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description="RangeFit-Q with output-fitted weight scales")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--method", default="rangefit", choices=sorted(PRESETS))
    parser.add_argument(
        "--all-weights",
        action="store_true",
        help="also store the CLIP vision tower, the embeddings and the lm_head with INT4 weights",
    )
    parser.add_argument("--data-dir", default="../data/scienceqa")
    parser.add_argument("--image-dir", default="", help="default <data-dir>/images")
    parser.add_argument("--samples", type=int, default=256, help="calibration answers")
    parser.add_argument("--val-samples", type=int, default=32, help="held-out answers (KL report)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0, help="seed of the calibration sampling")
    parser.add_argument("--out", required=True, help="output file of the INT4 model")
    parser.add_argument("--device", default="cuda")
    return parser


def main():
    """Entry point: teacher targets, quantization, scale refit and saving."""
    args = build_parser().parse_args()
    config = dataclasses.replace(PRESETS[args.method], all_weights=args.all_weights)
    tokenizer, model, image_processor = load_llava(args.model_path, vision_device=args.device)
    problems = scienceqa.load_problems(args.data_dir)
    samples = build_calibration(
        problems,
        scienceqa.load_split_ids(args.data_dir, "train"),
        tokenizer,
        image_processor,
        args.image_dir or os.path.join(args.data_dir, "images"),
        "train",
        args.samples + args.val_samples,
        args.seed,
    )
    train, held_out = samples[: args.samples], samples[args.samples :]
    start = time.time()
    model.to(args.device)
    targets = teacher_targets(model, samples, args.device)
    model.to("cpu")
    torch.cuda.empty_cache()
    print(
        f"[refit] FP16 teacher on {len(samples)} answers in {time.time() - start:.0f}s", flush=True
    )
    quantize_llava(model, config, args.device)
    pack_weights(model, args.device)
    model.to(args.device)
    model.eval()
    if held_out:
        print(
            f"[refit] held-out kl before {mean_kl(model, held_out, targets, args.device):.5f}",
            flush=True,
        )
    if args.epochs <= 0:
        print("[refit] --epochs 0: KL of the layer-wise quantized model only", flush=True)
        return
    start = time.time()
    refit_scales(
        model,
        train,
        targets,
        args.epochs,
        args.lr,
        args.device,
        log=lambda text: print(text, flush=True),
    )
    print(f"[refit] done in {time.time() - start:.0f}s", flush=True)
    if held_out:
        print(
            f"[refit] held-out kl after {mean_kl(model, held_out, targets, args.device):.5f}",
            flush=True,
        )
    save_quantized(model, config, args.out, norms=refitted_norms(model))
    print(f"[refit] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
