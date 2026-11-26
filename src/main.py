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

main.py
    - Quantizes LLaVA (FP16 / QuaRot / RangeFit-Q, W4A4) and evaluates it on ScienceQA

Example:
    python main.py --method rangefit --data-dir ../data/scienceqa --out
    ../results/rangefit_test.jsonl
"""

import argparse
import dataclasses
import gc
import json
import os
import time

import torch

from rangefit import scienceqa
from rangefit.engine import LlavaEngine
from rangefit.llava_model import load_llava

from rangefit.quantize_model import PRESETS, pack_weights, quantize_llava

DEFAULT_MODEL = "liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3"


def build_parser():
    """Builds the command-line parser.

    :return: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        description="W4A4 quantization of LLaVA and ScienceQA evaluation"
    )
    parser.add_argument(
        "--model-path", default=DEFAULT_MODEL, help="LLaVA checkpoint (HF name or path)"
    )
    parser.add_argument(
        "--method",
        default="rangefit",
        choices=["fp16"] + sorted(PRESETS),
        help="fp16 (no quantization), quarot (max-based A4 range) or rangefit (RangeFit-Q)",
    )
    parser.add_argument("--w-bits", type=int, default=None, help="weight bits (default 4)")
    parser.add_argument("--a-bits", type=int, default=None, help="activation bits (default 4)")
    parser.add_argument(
        "--act-clip",
        type=float,
        default=None,
        help="clip ratio of the max-based range, or alpha of the RangeFit range",
    )
    parser.add_argument(
        "--act-rms", type=int, default=None, choices=[0, 1], help="use the RangeFit range"
    )
    parser.add_argument(
        "--act-midrise", type=int, default=None, choices=[0, 1], help="use the midrise grid"
    )
    parser.add_argument(
        "--rot-seed", type=int, default=0, help="seed of the randomized Hadamard rotations"
    )
    parser.add_argument("--no-rotate", action="store_true", help="disable the Hadamard rotations")
    parser.add_argument(
        "--all-weights",
        action="store_true",
        help="also store the CLIP vision tower, the embeddings and the lm_head with INT4 weights",
    )
    parser.add_argument(
        "--save-quantized", default="", help="save the INT4 weight codes to this file"
    )
    parser.add_argument(
        "--load-quantized", default="", help="load INT4 weight codes instead of quantizing"
    )
    parser.add_argument(
        "--quantize-only", action="store_true", help="quantize (and save) without evaluation"
    )
    parser.add_argument(
        "--data-dir", default="../data/scienceqa", help="directory with problems.json"
    )
    parser.add_argument(
        "--image-dir", default="", help="ScienceQA image directory (default <data-dir>/images)"
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-chunks", type=int, default=1, help="split the questions into chunks")
    parser.add_argument("--chunk-idx", type=int, default=0, help="index of the chunk to evaluate")
    parser.add_argument(
        "--limit", type=int, default=0, help="evaluate only the first N questions of the chunk"
    )
    parser.add_argument("--out", default="", help="output jsonl file with the generated responses")
    parser.add_argument(
        "--slots", type=int, default=0, help="concurrent sequences (0 = from free GPU memory)"
    )
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--no-graph", action="store_true", help="disable CUDA graphs in the decoder"
    )
    parser.add_argument("--device", default="cuda")
    return parser


def resolve_config(args):
    """Builds the QuantConfig of a method preset, overridden by the explicit command-line options.

    :param args: parsed arguments
    :return: QuantConfig, or None for the fp16 baseline
    """
    if args.method == "fp16":
        return None
    overrides = {
        "w_bits": args.w_bits,
        "a_bits": args.a_bits,
        "act_clip": args.act_clip,
        "act_rms": None if args.act_rms is None else bool(args.act_rms),
        "act_midrise": None if args.act_midrise is None else bool(args.act_midrise),
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    return dataclasses.replace(
        PRESETS[args.method],
        rot_seed=args.rot_seed,
        rotate=not args.no_rotate,
        all_weights=args.all_weights,
        **overrides,
    )


def prepare_model(args, config):
    """Loads LLaVA, applies the quantization method and moves the model to the GPU.

    :param args: parsed arguments
    :param config: QuantConfig or None (fp16)
    :return: tuple (tokenizer, model, image_processor)
    """
    tokenizer, model, image_processor = load_llava(args.model_path, vision_device=args.device)
    if config is not None:
        start = time.time()
        quantize_llava(
            model,
            config,
            args.device,
            load_path=args.load_quantized or None,
            save_path=args.save_quantized or None,
        )
        print(f"[quant] {config} prepared in {time.time() - start:.0f}s", flush=True)
        if args.quantize_only:
            return tokenizer, model, image_processor
        print(
            f"[quant] {pack_weights(model, args.device)} linear layers in packed 4-bit mode",
            flush=True,
        )
    model.to(args.device)
    model.eval()
    return tokenizer, model, image_processor


def auto_slots(model, max_len):
    """Chooses the number of concurrent sequences from the free GPU memory (4 to 12, 6 GB kept
    free).

    :param model: model on the GPU
    :param max_len: maximum sequence length
    :return: number of slots
    """
    free, _ = torch.cuda.mem_get_info()
    per_slot = max_len * model.config.num_hidden_layers * 2 * model.config.hidden_size * 2
    return int(max(4, min(12, (free - 6e9) // per_slot)))


def read_records(path):
    """Reads a jsonl file of generated responses (missing file = no records).

    :param path: jsonl path
    :return: list of dicts
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def generate(args, model, tokenizer, samples, method):
    """Generates the responses of `samples`, appending them to args.out (resumable).

    On CUDA out-of-memory errors the number of slots is halved (the GPU may be shared) and the
    unfinished questions are retried.

    :param args: parsed arguments
    :param model: model on the GPU
    :param tokenizer: tokenizer
    :param samples: list of samples from `build_samples`
    :param method: method name written into every record
    """
    prompts = {s["id"]: s["prompt"] for s in samples}
    slots = args.slots or auto_slots(model, args.max_len)
    print(f"[run] {len(samples)} questions to go with {slots} slots", flush=True)
    remaining = samples
    with open(args.out, "a", encoding="utf-8") as out_file:

        def write(sample_id, text):
            record = {
                "question_id": sample_id,
                "prompt": prompts[sample_id],
                "text": text,
                "method": method,
            }
            out_file.write(json.dumps(record) + "\n")
            out_file.flush()

        while remaining:
            try:
                engine = LlavaEngine(
                    model,
                    tokenizer,
                    num_slots=slots,
                    max_new_tokens=args.max_new_tokens,
                    max_len=args.max_len,
                    use_graph=not args.no_graph,
                    device=args.device,
                )
                engine.run(remaining, callback=write)
                remaining = []
            except torch.OutOfMemoryError:
                engine = None
                gc.collect()
                torch.cuda.empty_cache()
                done = {str(r["question_id"]) for r in read_records(args.out)}
                remaining = [s for s in remaining if s["id"] not in done]
                if slots <= 2:
                    print("[run] out of memory even with 2 slots; waiting 120s", flush=True)
                    time.sleep(120)
                slots = max(2, slots // 2)
                print(f"[run] out of memory: {len(remaining)} left, {slots} slots", flush=True)


def main():
    """Entry point: quantize, generate the ScienceQA responses and print the accuracy."""
    args = build_parser().parse_args()
    config = resolve_config(args)
    if not args.quantize_only and not args.out:
        raise SystemExit("--out is required unless --quantize-only is given")
    tokenizer, model, image_processor = prepare_model(args, config)
    if args.quantize_only:
        return
    problems = scienceqa.load_problems(args.data_dir)
    ids = scienceqa.split_into_chunks(
        scienceqa.load_split_ids(args.data_dir, args.split), args.num_chunks, args.chunk_idx
    )
    if args.limit:
        ids = ids[: args.limit]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = {str(r["question_id"]) for r in read_records(args.out)}
    todo = [pid for pid in ids if pid not in done]
    print(f"[run] {len(ids)} questions in chunk, {len(ids) - len(todo)} already done", flush=True)
    samples = scienceqa.build_samples(
        problems,
        todo,
        tokenizer,
        image_processor,
        args.image_dir or os.path.join(args.data_dir, "images"),
        args.split,
    )
    if samples:
        start = time.time()
        generate(args, model, tokenizer, samples, args.method)
        print(f"[run] generation done in {time.time() - start:.0f}s", flush=True)
        if torch.cuda.is_available():
            print(
                f"[run] peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB",
                flush=True,
            )
    wanted = set(ids)
    records = [r for r in read_records(args.out) if str(r["question_id"]) in wanted]
    print(
        "[score]",
        args.out,
        scienceqa.format_scores(scienceqa.score_predictions(records, problems)),
        flush=True,
    )


if __name__ == "__main__":
    main()
