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

rangefit/scale_refit.py
    - Output-fitted weight ranges: the per-channel scales of the INT4 weights (and the RMSNorm
      gains) are refitted so that the output distribution of the W4A4 model matches the FP16 model

The RTN weight scales are chosen layer by layer (minimum weight MSE), so the errors of the 4-bit
weights and activations add up through the model without any correction.  The refit keeps every
INT4 code fixed and only rescales the rows of the weight matrices: W_j = s_j * exp(theta_j) * C_j.
The log-corrections theta (one per output channel of every INT4 layer) and the log-gains of the
RMSNorms are trained by minimizing the KL divergence between the next-token distributions of the
FP16 model (teacher, top-K) and of the W4A4 model on a few hundred ScienceQA training answers.
The 4-bit activations use a straight-through estimator.  After the refit the corrections are folded
into the stored scales and gains, so the inference cost and the model size do not change.
"""

import os
import random
import time

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.checkpoint import checkpoint

from rangefit.prompting import IMAGE_TOKEN_INDEX, build_chat_prompt, tokenize_with_image
from rangefit.quantize_model import quant_linears
from rangefit.scienceqa import OPTIONS, format_question

TOP_K = 32


def answer_text(problem):
    """Builds the reference response of a ScienceQA problem in the format of the LLaVA ScienceQA
    models ("<lecture> <solution> The answer is X.").

    :param problem: one entry of problems.json
    :return: response string
    """
    text = f"{problem['lecture']} {problem['solution']} The answer is {OPTIONS[problem['answer']]}."
    return text.replace("  ", " ").strip()


def build_calibration(problems, ids, tokenizer, image_processor, image_dir, split, count, seed=0):
    """Samples `count` training problems (half with an image if possible) and tokenizes prompt +
    answer.

    :param problems: dict from `scienceqa.load_problems`
    :param ids: candidate problem ids (e.g. the train split)
    :param tokenizer: LLaMA tokenizer
    :param image_processor: CLIP image processor
    :param image_dir: directory containing <split>/<problem id>/<image file>
    :param split: split name (sub-directory of `image_dir`)
    :param count: number of samples
    :param seed: random seed of the selection
    :return: list of dicts {id, input_ids, image, n_prompt}
    """
    rng = random.Random(seed)
    with_image = [pid for pid in ids if problems[pid]["image"] is not None]
    without_image = [pid for pid in ids if problems[pid]["image"] is None]
    rng.shuffle(with_image)
    rng.shuffle(without_image)
    num_images = min((count + 1) // 2, len(with_image))
    chosen = with_image[:num_images] + without_image[: count - num_images]
    rng.shuffle(chosen)
    samples = []
    for pid in chosen:
        problem = problems[pid]
        has_image = problem["image"] is not None
        prompt_ids = tokenize_with_image(
            build_chat_prompt(format_question(problem), has_image), tokenizer
        )
        answer_ids = tokenizer(
            answer_text(problem) + tokenizer.eos_token, add_special_tokens=False
        ).input_ids
        image = None
        if has_image:
            with Image.open(os.path.join(image_dir, split, pid, problem["image"])) as raw:
                image = image_processor.preprocess(raw, return_tensors="pt")["pixel_values"][0]
            image = image.half()
        samples.append(
            {
                "id": pid,
                "input_ids": torch.cat([prompt_ids, torch.tensor(answer_ids, dtype=torch.long)]),
                "image": image,
                "n_prompt": len(prompt_ids),
            }
        )
    return samples


def rms_norm(norm, x):
    """LLaMA RMSNorm with the (optionally refitted) gain of `norm`.

    :param norm: LlamaRMSNorm module (may carry a `refit_log_gain` parameter)
    :param x: hidden states
    :return: normalized hidden states in the dtype of x
    """
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    gain = norm.weight
    log_gain = getattr(norm, "refit_log_gain", None)
    if log_gain is not None:
        gain = (norm.refit_gain0 * torch.exp(log_gain)).to(x.dtype)
    return gain * xf.to(x.dtype)


def rotate_half(x):
    """Rotates half of the last dimension: (x1, x2) -> (-x2, x1) (RoPE helper)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def decoder_layer(layer, hidden, cos, sin):
    """Runs one LLaMA decoder layer on a single sequence (causal attention, no KV cache).

    :param layer: LlamaDecoderLayer whose linear layers may be QuantLinear modules
    :param hidden: tensor (1, T, hidden)
    :param cos: RoPE cosines (T, head_dim)
    :param sin: RoPE sines (T, head_dim)
    :return: output hidden states (1, T, hidden)
    """
    attn = layer.self_attn
    steps = hidden.shape[1]
    heads, head_dim = attn.num_heads, attn.head_dim
    x = rms_norm(layer.input_layernorm, hidden)
    query = attn.q_proj(x).view(1, steps, heads, head_dim).transpose(1, 2)
    key = attn.k_proj(x).view(1, steps, heads, head_dim).transpose(1, 2)
    value = attn.v_proj(x).view(1, steps, heads, head_dim).transpose(1, 2)
    query = query * cos + rotate_half(query) * sin
    key = key * cos + rotate_half(key) * sin
    out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(1, steps, heads * head_dim))
    x = rms_norm(layer.post_attention_layernorm, hidden)
    mlp = layer.mlp
    return hidden + mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))


def answer_logits(model, sample, device="cuda", use_checkpoint=False):
    """Computes the next-token logits at the answer positions of a teacher-forced sample.

    :param model: LLaVA-LLaMA model on `device`
    :param sample: dict from `build_calibration`
    :param device: device of the model
    :param use_checkpoint: recompute every decoder layer in the backward pass (saves memory)
    :return: float32 tensor (answer_length, vocab_size); row i predicts answer token i
    """
    decoder = model.get_model()
    ids = sample["input_ids"].to(device)
    image_pos = (ids == IMAGE_TOKEN_INDEX).nonzero()
    shift = 0
    if len(image_pos) > 0 and sample["image"] is not None:
        pos = image_pos[0].item()
        vision = decoder.vision_tower.features(sample["image"][None].to(device, torch.float16))
        features = decoder.mm_projector(vision)[0].to(torch.float16)
        hidden = torch.cat(
            [decoder.embed_tokens(ids[:pos]), features, decoder.embed_tokens(ids[pos + 1 :])], 0
        )
        shift = features.shape[0] - 1
    else:
        hidden = decoder.embed_tokens(ids[ids != IMAGE_TOKEN_INDEX])
    hidden = hidden[None]
    steps = hidden.shape[1]
    rotary = decoder.layers[0].self_attn.rotary_emb
    cos, sin = rotary(hidden, seq_len=steps)
    cos = cos.reshape(-1, cos.shape[-1])[:steps].to(hidden.dtype)
    sin = sin.reshape(-1, sin.shape[-1])[:steps].to(hidden.dtype)
    for layer in decoder.layers:
        if use_checkpoint:
            hidden = checkpoint(decoder_layer, layer, hidden, cos, sin, use_reentrant=False)
        else:
            hidden = decoder_layer(layer, hidden, cos, sin)
    start = sample["n_prompt"] - 1 + shift
    positions = torch.arange(start, len(ids) - 1 + shift, device=device)
    return model.lm_head(rms_norm(decoder.norm, hidden[0, positions])).float()


@torch.no_grad()
def teacher_targets(model, samples, device="cuda", top_k=TOP_K):
    """Computes the top-K next-token log-probabilities of the (FP16) model at the answer positions.

    :param model: model on `device`
    :param samples: list from `build_calibration`
    :param device: device of the model
    :param top_k: number of kept log-probabilities per position
    :return: dict sample id -> {"logp": fp16 (L, K), "index": int32 (L, K)} on the CPU
    """
    targets = {}
    for sample in samples:
        logp = F.log_softmax(answer_logits(model, sample, device), -1)
        values, index = logp.topk(top_k, -1)
        targets[sample["id"]] = {"logp": values.half().cpu(), "index": index.int().cpu()}
    return targets


def topk_kl(logits, target_logp, target_index):
    """KL(teacher || student) per position from the teacher's top-K log-probabilities.

    The probability mass outside the top-K of the teacher is merged into one "tail" outcome.

    :param logits: student logits (L, vocab)
    :param target_logp: teacher log-probabilities of its top-K tokens (L, K)
    :param target_index: token ids of the teacher's top-K (L, K)
    :return: tensor (L,) of KL divergences
    """
    logq = F.log_softmax(logits.float(), -1)
    target_logp = target_logp.float()
    p_top = target_logp.exp()
    q_top = logq.gather(-1, target_index.long())
    tail_p = (1 - p_top.sum(-1)).clamp(min=1e-8)
    tail_q = (1 - q_top.exp().sum(-1)).clamp(min=1e-8)
    return (p_top * (target_logp - q_top)).sum(-1) + tail_p * (tail_p.log() - tail_q.log())


class ScaleRefit:
    """Trainable log-corrections of the INT4 weight scales and of the RMSNorm gains of a packed
    W4A4 LLaVA model."""

    def __init__(self, model, tune_norms=True):
        """Attaches the trainable parameters (all zeros: the model is unchanged at the start).

        :param model: quantized model after `pack_weights` (on the GPU)
        :param tune_norms: also refit the RMSNorm gains of the LLM
        """
        self.model = model
        for param in model.parameters():
            param.requires_grad_(False)
        self.linears = [m for _, m in quant_linears(model) if m.packed_weight is not None]
        self.scale_params = []
        for module in self.linears:
            module.log_scale = nn.Parameter(torch.zeros_like(module.weight_scale))
            self.scale_params.append(module.log_scale)
        self.norms = []
        self.norm_params = []
        if tune_norms:
            decoder = model.get_model()
            for layer in decoder.layers:
                self.norms += [layer.input_layernorm, layer.post_attention_layernorm]
            self.norms.append(decoder.norm)
            for norm in self.norms:
                norm.refit_gain0 = norm.weight.detach().float().clone()
                norm.refit_log_gain = nn.Parameter(torch.zeros_like(norm.refit_gain0))
                self.norm_params.append(norm.refit_log_gain)

    def num_parameters(self):
        """Returns the number of trained values."""
        return sum(p.numel() for p in self.scale_params + self.norm_params)

    @torch.no_grad()
    def commit(self):
        """Folds the corrections into the stored scales and gains and removes the parameters."""
        for module in self.linears:
            module.weight_scale = (module.weight_scale * torch.exp(module.log_scale)).contiguous()
            module.log_scale = None
        for norm in self.norms:
            gain = norm.refit_gain0 * torch.exp(norm.refit_log_gain)
            norm.weight.data = gain.to(norm.weight.dtype)
            del norm.refit_log_gain
            del norm.refit_gain0


def mean_kl(model, samples, targets, device="cuda"):
    """Average top-K KL divergence of `model` to the teacher over `samples`.

    :param model: model on `device`
    :param samples: list from `build_calibration`
    :param targets: dict from `teacher_targets`
    :param device: device of the model
    :return: float
    """
    total = 0.0
    with torch.no_grad():
        for sample in samples:
            target = targets[sample["id"]]
            logits = answer_logits(model, sample, device)
            total += (
                topk_kl(logits, target["logp"].to(device), target["index"].to(device)).mean().item()
            )
    return total / max(1, len(samples))


def refit_scales(model, samples, targets, epochs=2, lr=2e-4, device="cuda", log=print):
    """Trains the scale and gain corrections (Adam, cosine learning rate, one sample per step).

    :param model: packed W4A4 model on `device`
    :param samples: calibration samples from `build_calibration`
    :param targets: dict from `teacher_targets`
    :param epochs: passes over the samples
    :param lr: peak learning rate
    :param device: device of the model
    :param log: logging function
    :return: list of the mean KL of every epoch
    """
    refit = ScaleRefit(model)
    log(
        f"[refit] {len(refit.linears)} INT4 layers, {len(refit.norms)} norms, "
        f"{refit.num_parameters()} trained values"
    )
    optimizer = torch.optim.Adam(refit.scale_params + refit.norm_params, lr=lr)
    steps = epochs * len(samples)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=256.0, growth_interval=100, enabled=str(device).startswith("cuda")
    )
    rng = random.Random(0)
    history = []
    start = time.time()
    for epoch in range(epochs):
        order = list(range(len(samples)))
        rng.shuffle(order)
        total = 0.0
        for count, index in enumerate(order, 1):
            sample = samples[index]
            target = targets[sample["id"]]
            logits = answer_logits(model, sample, device, use_checkpoint=True)
            loss = topk_kl(logits, target["logp"].to(device), target["index"].to(device)).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
            if count % 32 == 0:
                log(
                    f"[refit] epoch {epoch} step {count}/{len(samples)} "
                    f"kl {total / count:.5f} ({time.time() - start:.0f}s)"
                )
        history.append(total / len(samples))
        log(f"[refit] epoch {epoch} mean kl {history[-1]:.5f}")
    refit.commit()
    return history


def refitted_norms(model):
    """Returns the RMSNorm gains of the LLM (saved next to the INT4 codes after a refit).

    :param model: LLaVA-LLaMA model
    :return: dict name -> fp16 CPU tensor
    """
    decoder = model.get_model()
    norms = {"norm": decoder.norm.weight.detach().cpu()}
    for index, layer in enumerate(decoder.layers):
        for name in ("input_layernorm", "post_attention_layernorm"):
            norms[f"layers.{index}.{name}"] = getattr(layer, name).weight.detach().cpu()
    return norms
