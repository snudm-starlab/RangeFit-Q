Utilities
=========

ScienceQA data and scoring
--------------------------

.. py:module:: rangefit.scienceqa

.. autofunction:: rangefit.scienceqa.load_split_ids

.. autofunction:: rangefit.scienceqa.build_samples

.. autofunction:: rangefit.scienceqa.score_predictions

Compression accounting
----------------------

.. py:module:: rangefit.compression

Run ``bash scripts/report_compression.sh`` from the repository root to
print the estimated weight memory and bit operations of one decoding step.

.. autofunction:: rangefit.compression.weight_memory

.. autofunction:: rangefit.compression.decode_step_bops
