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

rangefit/llava_model.py
    - Minimal LLaVA (LLaMA + linear projector + CLIP ViT) model definition and checkpoint loading

Only the parts needed for inference are defined: the module names match the LLaVA checkpoints (e.g.
liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3), so the weights load with `from_pretrained`. The
CLIP vision tower is not stored in LLaVA checkpoints and is loaded separately from its own
repository.
"""

import time

import torch
from torch import nn
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
    LlamaConfig,
    LlamaModel,
    LlamaPreTrainedModel,
)


class LlavaConfig(LlamaConfig):
    """LLaMA configuration extended with the LLaVA multimodal fields (mm_hidden_size,
    mm_vision_tower, ...)."""

    model_type = "llava"


class CLIPVisionEncoder(nn.Module):
    """CLIP ViT image encoder returning the patch features of one hidden layer (LLaVA
    convention)."""

    def __init__(self, name_or_path, select_layer=-2, select_feature="patch"):
        """Loads the CLIP vision model and its image processor.

        :param name_or_path: Hugging Face name or local path of the CLIP model
        :param select_layer: index of the hidden state used as image features
        :param select_feature: "patch" (drop the CLS token) or "cls_patch"
        """
        super().__init__()
        if select_feature not in ("patch", "cls_patch"):
            raise ValueError(f"unexpected select_feature {select_feature}")
        self.image_processor = CLIPImageProcessor.from_pretrained(name_or_path)
        self.vision_tower = CLIPVisionModel.from_pretrained(name_or_path)
        self.vision_tower.requires_grad_(False)
        self.select_layer = select_layer
        self.select_feature = select_feature

    @torch.no_grad()
    def forward(self, images):
        """Encodes a batch of preprocessed images.

        :param images: tensor (batch, 3, height, width)
        :return: tensor (batch, num_patches, vision_hidden) in the dtype of `images`
        """
        return self.features(images)

    def features(self, images):
        """Encodes a batch of preprocessed images with autograd enabled (used by the scale refit).

        :param images: tensor (batch, 3, height, width)
        :return: tensor (batch, num_patches, vision_hidden) in the dtype of `images`
        """
        param = next(self.vision_tower.parameters())
        outputs = self.vision_tower(
            images.to(device=param.device, dtype=param.dtype), output_hidden_states=True
        )
        features = outputs.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            features = features[:, 1:]
        return features.to(images.dtype)


class LlavaLlamaModel(LlamaModel):  # pylint: disable=too-many-ancestors
    """LLaMA decoder with the multimodal projector of LLaVA (the vision tower is attached after
    loading)."""

    config_class = LlavaConfig

    def __init__(self, config):
        """Builds the decoder and the projector.

        :param config: LlavaConfig
        """
        super().__init__(config)
        self.mm_projector = nn.Linear(config.mm_hidden_size, config.hidden_size)
        self.vision_tower = None


class LlavaLlamaForCausalLM(LlamaPreTrainedModel):
    """LLaVA-LLaMA: decoder, projector, vision tower and language-model head."""

    config_class = LlavaConfig

    def __init__(self, config):
        """Builds the model.

        :param config: LlavaConfig
        """
        super().__init__(config)
        self.model = LlavaLlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_model(self):
        """Returns the decoder (with the projector and the vision tower)."""
        return self.model

    def get_input_embeddings(self):
        """Returns the token embedding table."""
        return self.model.embed_tokens

    def get_output_embeddings(self):
        """Returns the language-model head."""
        return self.lm_head

    def encode_images(self, images):
        """Maps images to LLM input embeddings: projector(CLIP features).

        :param images: tensor (batch, 3, height, width)
        :return: tensor (batch, num_patches, hidden_size)
        """
        return self.model.mm_projector(self.model.vision_tower(images))


def load_llava(model_path, vision_device="cuda", verbose=True):
    """Loads a LLaVA checkpoint in fp16.

    The LLM stays on the CPU so that the offline transforms (rotation, weight quantization) can be
    applied before it is moved to the GPU; the CLIP vision tower is placed on `vision_device`.

    :param model_path: Hugging Face name or local path of the LLaVA checkpoint
    :param vision_device: device of the vision tower
    :param verbose: print the loading time
    :return: tuple (tokenizer, model, image_processor)
    """
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained(
        model_path, low_cpu_mem_usage=True, torch_dtype=torch.float16
    )
    config = model.config
    encoder = CLIPVisionEncoder(
        config.mm_vision_tower,
        getattr(config, "mm_vision_select_layer", -2),
        getattr(config, "mm_vision_select_feature", "patch"),
    )
    model.get_model().vision_tower = encoder.to(device=vision_device, dtype=torch.float16)
    model.eval()
    if verbose:
        print(f"[load] {model_path} in {time.time() - start:.0f}s", flush=True)
    return tokenizer, model, encoder.image_processor
