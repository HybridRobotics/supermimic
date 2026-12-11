"""MLX port of SuperMimic's learning stack, for Apple silicon.

Added by Hongyi Hao, 2026. Mirrors the torch modules (models, representation
math, world-model env, learners, optimizers, replay buffer) on ``mlx.core``;
the simulator stays in torch, and :mod:`supermimic.mlx.bridge` is the only
place the two meet. Parameters are flat dicts keyed like the torch
``state_dict``, so weights cross the boundary by name in both directions.

MLX computes float32 matmuls on the GPU at TF32 precision by default (about
1e-3 relative error on the M5). torch, the CUDA reference and the parity tests
use full float32, so this package turns TF32 off unless ``MLX_ENABLE_TF32`` is
already set. MLX reads the variable at the first matmul, so set it before then.
"""

import os

os.environ.setdefault("MLX_ENABLE_TF32", "0")
