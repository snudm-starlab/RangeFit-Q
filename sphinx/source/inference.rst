Inference
=========

The inference path loads the LLaVA model and the CLIP vision tower, formats
each ScienceQA question as a multimodal prompt, and generates answers with
batched greedy decoding.

Model loading
-------------

.. py:module:: rangefit.llava_model

.. autoclass:: rangefit.llava_model.LlavaLlamaForCausalLM

.. autofunction:: rangefit.llava_model.load_llava

Multimodal prompts
------------------

.. py:module:: rangefit.prompting

.. autofunction:: rangefit.prompting.build_chat_prompt

.. autofunction:: rangefit.prompting.tokenize_with_image

Batched decoding
----------------

.. py:module:: rangefit.engine

.. autoclass:: rangefit.engine.LlavaEngine
   :members: run
