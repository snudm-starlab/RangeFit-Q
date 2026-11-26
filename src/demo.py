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

demo.py
    - Answers a few ScienceQA questions with the (quantized) model and prints question and response

Example:
    python demo.py --method rangefit --data-dir ../data/scienceqa --ids 5 14
"""

from main import build_parser, prepare_model, resolve_config
from rangefit import scienceqa
from rangefit.engine import LlavaEngine


def describe(problem, response):
    """Formats one answered problem for printing.

    :param problem: entry of problems.json
    :param response: generated response
    :return: multi-line string
    """
    predicted = scienceqa.extract_answer(response)
    truth = scienceqa.OPTIONS[problem["answer"]]
    verdict = "correct" if predicted == truth else "wrong"
    return (
        f"Q: {scienceqa.format_question(problem)}\n"
        f"A: {response}\n"
        f"predicted {predicted}, answer {truth} -> {verdict}"
    )


def main():
    """Entry point: quantizes the model and answers the requested questions."""
    parser = build_parser()
    parser.add_argument("--ids", nargs="+", default=["5"], help="ScienceQA problem ids")
    args = parser.parse_args()
    tokenizer, model, image_processor = prepare_model(args, resolve_config(args))
    problems = scienceqa.load_problems(args.data_dir)
    image_dir = args.image_dir or f"{args.data_dir}/images"
    samples = scienceqa.build_samples(
        problems, args.ids, tokenizer, image_processor, image_dir, args.split
    )
    engine = LlavaEngine(
        model,
        tokenizer,
        num_slots=1,
        max_new_tokens=args.max_new_tokens,
        max_len=args.max_len,
        use_graph=not args.no_graph,
        device=args.device,
    )
    responses = engine.run(samples, log_every=0)
    for pid in args.ids:
        print(f"--- problem {pid}\n{describe(problems[pid], responses[pid])}")


if __name__ == "__main__":
    main()
