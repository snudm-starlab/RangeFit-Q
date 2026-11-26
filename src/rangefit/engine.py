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

rangefit/engine.py
    - Greedy decoding engine for LLaVA-LLaMA with a static KV cache and continuous batching

* The KV cache is preallocated for `num_slots` sequences; a finished slot is refilled with the next
  prompt (continuous batching), so long generations do not stall the other sequences.
* The decode step can be captured in CUDA graphs (one graph per KV-length bucket).
* The engine calls the sub-modules of the Hugging Face LlamaDecoderLayer directly, so any linear
  modules inside the layers (e.g. QuantLinear) are used as they are.

Numerics follow the Hugging Face LLaMA implementation (fp16 weights and activations, RoPE tables in
fp16), except that attention uses torch scaled_dot_product_attention.
"""

import math
import time

import torch
import torch.nn.functional as F

from rangefit.prompting import IMAGE_TOKEN_INDEX


def rotate_half(x):
    """Rotates half of the hidden dimension: (x1, x2) -> (-x2, x1) (RoPE helper).

    :param x: tensor (..., head_dim)
    :return: rotated tensor of the same shape
    """
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class LlavaEngine:
    """Greedy decoder with a static KV cache of `num_slots` sequences."""

    def __init__(
        self,
        model,
        tokenizer,
        num_slots=16,
        max_new_tokens=1024,
        max_len=2048,
        use_graph=True,
        device="cuda",
        prefill_batch=4,
        bucket=256,
    ):
        """Allocates the KV cache and the static decode buffers.

        :param model: LLaVA-LLaMA model (already on `device`)
        :param tokenizer: tokenizer used to decode the generated ids
        :param num_slots: number of sequences decoded concurrently
        :param max_new_tokens: maximum number of generated tokens per sequence
        :param max_len: maximum total length (prompt + generation) of a sequence
        :param prefill_batch: number of prompts prefilled together when slots are free
        :param bucket: granularity of the KV length of the decode step (one CUDA graph per bucket)
        :param use_graph: capture the decode step in CUDA graphs
        :param device: CUDA device
        """
        self.model = model
        self.tokenizer = tokenizer
        self.decoder = model.get_model()
        config = model.config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.hidden = config.hidden_size
        self.num_slots = num_slots
        self.max_new_tokens = max_new_tokens
        self.max_len = max_len
        self.use_graph = use_graph
        self.device = torch.device(device)
        if prefill_batch < 1 or bucket < 1:
            raise ValueError("prefill_batch and bucket must be positive")
        self.bucket = bucket
        self.prefill_batch = prefill_batch
        rotary = self.decoder.layers[0].self_attn.rotary_emb
        rotary(torch.zeros(1, dtype=torch.float16, device=self.device), seq_len=max_len)
        self.cos = rotary.cos_cached[0, 0, :max_len].to(self.device, torch.float16)
        self.sin = rotary.sin_cached[0, 0, :max_len].to(self.device, torch.float16)
        shape = (num_slots, self.num_heads, max_len, self.head_dim)
        num_layers = len(self.decoder.layers)
        self.k_cache = [
            torch.zeros(shape, dtype=torch.float16, device=self.device) for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros(shape, dtype=torch.float16, device=self.device) for _ in range(num_layers)
        ]
        self.static = {
            "token": torch.zeros(num_slots, dtype=torch.long, device=self.device),
            "pos": torch.zeros(num_slots, dtype=torch.long, device=self.device),
            "out": torch.zeros(num_slots, dtype=torch.long, device=self.device),
        }
        self.slot_index = torch.arange(num_slots, device=self.device)
        self.graphs = {}
        self.masks = {}

    def _rope(self, x, pos):
        """Applies rotary position embeddings to x (batch, heads, time, head_dim) at positions
        pos."""
        cos = self.cos[pos].unsqueeze(1)
        sin = self.sin[pos].unsqueeze(1)
        return x * cos + rotate_half(x) * sin

    def _layer(self, layer_index, layer, hidden, pos, slots=None, mask=None, kv_len=None):
        """Runs one decoder layer.

        Prefill (slots given): hidden (n, T, C) right-padded prompts, writes the KV cache rows
        `slots`. Decode (slots None): hidden (num_slots, 1, C), writes the cache at `pos` and
        attends to [0, kv_len).
        """
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        batch, steps, _ = x.shape
        query = attn.q_proj(x).view(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)
        key = attn.k_proj(x).view(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)
        value = attn.v_proj(x).view(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)
        query = self._rope(query, pos)
        key = self._rope(key, pos)
        if slots is not None:
            self.k_cache[layer_index][slots, :, :steps] = key
            self.v_cache[layer_index][slots, :, :steps] = value
            out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        else:
            position = pos[:, 0]
            self.k_cache[layer_index][self.slot_index, :, position] = key[:, :, 0]
            self.v_cache[layer_index][self.slot_index, :, position] = value[:, :, 0]
            out = F.scaled_dot_product_attention(
                query,
                self.k_cache[layer_index][:, :, :kv_len],
                self.v_cache[layer_index][:, :, :kv_len],
                attn_mask=mask,
            )
        out = out.transpose(1, 2).reshape(batch, steps, self.hidden)
        hidden = hidden + attn.o_proj(out)
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    def _get_mask(self, kv_len):
        """Returns the static attention-mask buffer (num_slots, 1, 1, kv_len) of a KV-length
        bucket."""
        if kv_len not in self.masks:
            self.masks[kv_len] = torch.zeros(
                self.num_slots, 1, 1, kv_len, dtype=torch.bool, device=self.device
            )
        return self.masks[kv_len]

    def _decode_body(self, kv_len):
        """One decode step for all slots: reads static["token"/"pos"], writes the argmax into
        static["out"]."""
        mask = self.masks[kv_len]
        hidden = self.decoder.embed_tokens(self.static["token"])[:, None]
        pos = self.static["pos"][:, None]
        for layer_index, layer in enumerate(self.decoder.layers):
            hidden = self._layer(layer_index, layer, hidden, pos, mask=mask, kv_len=kv_len)
        logits = self.model.lm_head(self.decoder.norm(hidden)[:, 0])
        self.static["out"].copy_(logits.argmax(-1))

    def _decode(self, kv_len):
        """Runs one decode step, replaying (and capturing on first use) the CUDA graph of the
        bucket."""
        self._get_mask(kv_len)
        if not self.use_graph:
            self._decode_body(kv_len)
            return
        if kv_len not in self.graphs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._decode_body(kv_len)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._decode_body(kv_len)
            self.graphs[kv_len] = graph
        self.graphs[kv_len].replay()

    def embed(self, samples):
        """Builds the input embeddings of prompts, inserting the projected image features at the
        image token.

        :param samples: list of dicts with "input_ids" (1-D LongTensor) and "image" (tensor or None)
        :return: list of tensors (length_i, hidden)
        """
        images = [s["image"] for s in samples if s["image"] is not None]
        features = None
        if images:
            features = self.model.encode_images(
                torch.stack(images).to(device=self.device, dtype=torch.float16)
            )
        embeds = []
        image_count = 0
        for sample in samples:
            ids = sample["input_ids"].to(self.device)
            image_pos = (ids == IMAGE_TOKEN_INDEX).nonzero()
            if len(image_pos) > 0 and sample["image"] is not None:
                pos = image_pos[0].item()
                embeds.append(
                    torch.cat(
                        [
                            self.decoder.embed_tokens(ids[:pos]),
                            features[image_count].to(torch.float16),
                            self.decoder.embed_tokens(ids[pos + 1 :]),
                        ],
                        dim=0,
                    )
                )
                image_count += 1
            else:
                embeds.append(self.decoder.embed_tokens(ids[ids != IMAGE_TOKEN_INDEX]))
        return embeds

    @torch.no_grad()
    def prefill(self, samples, slots):
        """Runs the prompts of `samples` (right-padded into one batch) and fills the KV cache rows
        `slots`.

        :param samples: list of samples
        :param slots: list of KV-cache slot indices, one per sample
        :return: tuple (prompt lengths, first generated token ids)
        """
        embeds = self.embed(samples)
        lengths = [e.shape[0] for e in embeds]
        steps = max(lengths)
        hidden = torch.zeros(
            len(embeds), steps, self.hidden, dtype=torch.float16, device=self.device
        )
        for index, emb in enumerate(embeds):
            hidden[index, : emb.shape[0]] = emb
        pos = torch.arange(steps, device=self.device)[None].expand(len(embeds), steps)
        slot_tensor = torch.tensor(slots, device=self.device)
        for layer_index, layer in enumerate(self.decoder.layers):
            hidden = self._layer(layer_index, layer, hidden, pos, slots=slot_tensor)
        last = torch.tensor([length - 1 for length in lengths], device=self.device)
        hidden = self.decoder.norm(hidden[torch.arange(len(embeds), device=self.device), last])
        return lengths, self.model.lm_head(hidden).argmax(-1).tolist()

    def _start(self, queue, free, active):
        """Moves prompts from `queue` into free slots (prefilled in batches of `prefill_batch`)."""
        while free and queue:
            take = min(len(free), self.prefill_batch, len(queue))
            batch = [queue.pop(0) for _ in range(take)]
            slots = [free.pop(0) for _ in range(take)]
            lengths, first = self.prefill(batch, slots)
            for sample, slot, length, token in zip(batch, slots, lengths, first):
                budget = min(self.max_new_tokens, self.max_len - length - 1)
                if budget < self.max_new_tokens:
                    print(
                        f"[engine] warning: prompt {sample['id']} has {length} tokens; "
                        f"generation budget capped to {budget}",
                        flush=True,
                    )
                active[slot] = {"sample": sample, "len": length, "gen": [token], "budget": budget}

    def _finish(self, active, free, callback):
        """Releases the slots whose sequence emitted EOS or reached its budget; returns their
        results."""
        results = {}
        for slot in list(active.keys()):
            state = active[slot]
            generated = state["gen"]
            if generated[-1] != self.tokenizer.eos_token_id and len(generated) < state["budget"]:
                continue
            if generated[-1] == self.tokenizer.eos_token_id:
                generated = generated[:-1]
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            results[state["sample"]["id"]] = text
            if callback is not None:
                callback(state["sample"]["id"], text)
            del active[slot]
            free.append(slot)
        return results

    def _step(self, active):
        """Runs one decode step for all active slots and appends the generated tokens."""
        tokens = torch.full((self.num_slots,), self.tokenizer.eos_token_id, dtype=torch.long)
        positions = torch.zeros(self.num_slots, dtype=torch.long)
        longest = max(state["len"] + 1 for state in active.values())
        kv_len = min(self.max_len, int(math.ceil(longest / self.bucket)) * self.bucket)
        mask = torch.zeros(self.num_slots, 1, 1, kv_len, dtype=torch.bool)
        mask[:, 0, 0, 0] = True  # idle slots attend to position 0 only (their output is ignored)
        for slot, state in active.items():
            tokens[slot] = state["gen"][-1]
            positions[slot] = state["len"]
            mask[slot, 0, 0, : state["len"] + 1] = True
        self._get_mask(kv_len).copy_(mask.to(self.device, non_blocking=True))
        self.static["token"].copy_(tokens.to(self.device, non_blocking=True))
        self.static["pos"].copy_(positions.to(self.device, non_blocking=True))
        self._decode(kv_len)
        out = self.static["out"].tolist()
        for slot, state in active.items():
            state["gen"].append(out[slot])
            state["len"] += 1

    @torch.no_grad()
    def run(self, samples, callback=None, log_every=200):
        """Greedily decodes all samples.

        :param samples: list of dicts {id, input_ids, image}
        :param callback: optional function callback(id, text) called when a sequence finishes
        :param log_every: print the progress every `log_every` finished sequences (0 = never)
        :return: dict id -> generated text
        """
        queue = list(samples)
        free = list(range(self.num_slots))
        active = {}
        results = {}
        start = time.time()
        while queue or active:
            if free and queue:
                self._start(queue, free, active)
            for sample_id, text in self._finish(active, free, callback).items():
                results[sample_id] = text
                if log_every and len(results) % log_every == 0:
                    elapsed = time.time() - start
                    print(
                        f"[engine] {len(results)}/{len(samples)} done, {elapsed:.0f}s, "
                        f"{elapsed / len(results):.2f}s/q",
                        flush=True,
                    )
            if not active or (free and queue):
                continue
            self._step(active)
        return results
