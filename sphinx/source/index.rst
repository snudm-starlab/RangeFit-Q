RangeFit-Q documentation
========================

RangeFit-Q fits the quantization ranges of a vision-language model to its
activation and output distributions. This repository implements the method for
LLaVA-v1.3-13B and evaluates it on ScienceQA.

Prerequisites
=============

The experiments use Python 3.10, PyTorch 2.9.1 with CUDA 12.8,
Transformers 4.31.0, and Triton 3.5.1. They were run on an NVIDIA
A100 80 GB GPU. Allow about 8 GB of GPU memory for the model in packed
mode and about 20 GB in total with the default concurrent sequences.
The scale refit needs about 28 GB while the FP16 teacher is on the GPU.

Install the runtime dependencies from the repository root:

.. code-block:: bash

   pip install -r requirements.txt

Usage
=====

Data and model
--------------

Download the ScienceQA questions, split definitions, and train and test images:

.. code-block:: bash

   bash scripts/download_scienceqa.sh

The data is written to ``data/scienceqa/``. LLaVA and the CLIP vision tower
are downloaded from the Hugging Face Hub on first use.

Quantization and scale refit
----------------------------

Create a RangeFit-Q checkpoint on GPU 0:

.. code-block:: bash

   bash scripts/refit_scales.sh 0

The script uses ScienceQA training answers to refit the weight scales and
RMSNorm gains against the FP16 model. It writes the packed codes, quantization
configuration, and refitted gains to ``checkpoints/rangefit_q.pt``.
Loading this file still uses the original LLaVA checkpoint.

Evaluation
----------

Evaluate the saved model on the ScienceQA test split and check the score:

.. code-block:: bash

   bash scripts/eval_scienceqa.sh rangefit_q 0
   bash scripts/verify_targets.sh rangefit_q

The evaluation writes ``results/rangefit_q_test.c0.jsonl``. The check
requires answers for all 4,241 test questions and at least 81.5% accuracy.

Demo and unit tests
-------------------

To inspect answers for two ScienceQA test questions, load the saved
checkpoint and pass their IDs to the demo:

.. code-block:: bash

   python src/demo.py --method rangefit --all-weights \
       --load-quantized checkpoints/rangefit_q.pt \
       --data-dir data/scienceqa --ids 5 14

The demo prints each question and its generated response. Run the unit
tests with ``bash scripts/run_unittest.sh``. The GPU kernel tests require
both CUDA and Triton.

Code Description
================

.. code-block:: text

   RangeFit-Q/
   ├── scripts/       # Data download, refit, evaluation, and verification
   ├── src/
   │   ├── refit.py   # Create the refitted INT4 checkpoint
   │   ├── main.py    # Quantize and evaluate on ScienceQA
   │   ├── demo.py    # Answer selected ScienceQA questions
   │   └── rangefit/  # Quantization, model, inference, and evaluation utilities
   ├── sphinx/
   │   └── source/    # Sphinx source files
   └── README.md

To build the documentation locally, install the documentation dependencies
and run Sphinx from the repository root:

.. code-block:: bash

   pip install -r sphinx/requirements.txt
   make -C sphinx html

The generated documentation starts at ``sphinx/build/html/index.html``.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   modules
   inference
   utils
