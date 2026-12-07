Utilities
=========

ScienceQA data and scoring
--------------------------

.. py:module:: rangefit.scienceqa

To split the ScienceQA test evaluation across two GPUs, assign a distinct
chunk index to each run. Score the two JSONL files together afterwards:

.. code-block:: bash

   bash scripts/eval_scienceqa.sh rangefit_q 0 2 0
   bash scripts/eval_scienceqa.sh rangefit_q 1 2 1
   python src/score_results.py results/rangefit_q_test.c0.jsonl \
       results/rangefit_q_test.c1.jsonl

.. autofunction:: rangefit.scienceqa.load_split_ids

.. autofunction:: rangefit.scienceqa.build_samples

.. autofunction:: rangefit.scienceqa.score_predictions

Compression accounting
----------------------

.. py:module:: rangefit.compression

Run ``bash scripts/report_compression.sh`` from the repository root to
print the estimated weight memory and bit operations of one decoding step.

Weight memory includes FP32 scales for packed weights. The BOP estimate
counts the language model's linear layers and FP16 attention operations
at the specified context length. It omits the vision tower and projector,
which run during image processing.

.. autofunction:: rangefit.compression.weight_memory

.. autofunction:: rangefit.compression.decode_step_bops
