"""Parity tests for the MLX backend (added by Hongyi Hao, 2026).

Both backends run in float32 with MLX's TF32 matmuls off (``MLX_ENABLE_TF32=0``;
MLX reads it once, at its first matmul). Without MLX (e.g. Linux CI) the tests
here are not collected.
"""

import importlib.util
import os

import pytest

os.environ["MLX_ENABLE_TF32"] = "0"

if importlib.util.find_spec("mlx") is None:
  collect_ignore_glob = ["test_*.py"]
else:
  import mlx.core as mx

  @pytest.fixture(params=["cpu", "gpu"])
  def device(request):
    """Run the MLX side on the CPU and on the GPU."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == "cpu" else mx.gpu)
    yield request.param
    mx.set_default_device(previous)
