"""Sphinx configuration for RangeFit-Q."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

project = "RangeFit-Q"
author = "Hyunwoo Yang and U Kang"
release = "1.1.0"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]
# The Python kernel wrappers can be documented on hosts without CUDA or Triton.
autodoc_mock_imports = ["triton"]
html_theme = "sphinx_rtd_theme"
