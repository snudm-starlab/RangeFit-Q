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

The decoder preallocates an FP16 KV cache for a fixed number of concurrent
sequences. When a sequence finishes, the next prompt can reuse its slot
while other sequences continue decoding.

Use ``--slots 1`` with ``src/main.py`` to evaluate one question at a time.
The default ``--slots 0`` selects a slot count based on available GPU memory.
By default, the CUDA decode step uses a graph for each KV-length bucket.
Pass ``--no-graph`` to run the decode step without graph capture.

.. autoclass:: rangefit.engine.LlavaEngine
   :members: run
