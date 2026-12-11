"""The one boundary between torch and MLX: torch (CPU) -> numpy -> ``mx.array``
and back, for tensors and for module state.

Added by Hongyi Hao, 2026. MLX models keep their state as two flat dicts keyed
like the torch module's ``state_dict``: ``params`` (the torch parameters, which
are trained) and ``buffers`` (normalizer statistics, action scale/offset).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import torch
import torch.nn as nn

Params = dict[str, mx.array]


def to_mx(x: torch.Tensor | np.ndarray, dtype: mx.Dtype | None = None) -> mx.array:
  """A copy of ``x`` as an ``mx.array`` (float64 is narrowed to float32)."""
  if isinstance(x, torch.Tensor):
    x = x.detach().cpu().numpy()
  if x.dtype == np.float64:
    x = x.astype(np.float32)
  out = mx.array(x)
  return out if dtype is None else out.astype(dtype)


def to_torch(x: mx.array, device: torch.device | str = "cpu") -> torch.Tensor:
  return torch.from_numpy(np.array(x, copy=True)).to(device)


@dataclass
class ModelState:
  """One model's live state, shared by everything that trains or reads it."""

  params: Params
  buffers: Params

  @staticmethod
  def from_torch(module: nn.Module) -> ModelState:
    return ModelState(*module_state(module))


def module_state(module: nn.Module) -> tuple[Params, Params]:
  """``(params, buffers)`` of ``module`` as MLX arrays, keyed like its state_dict."""
  params = {name: to_mx(p) for name, p in module.named_parameters()}
  buffers = {name: to_mx(b) for name, b in module.named_buffers()}
  return params, buffers


@torch.no_grad()
def load_module_state(module: nn.Module, params: Params, buffers: Params) -> None:
  """Copy MLX ``params`` and ``buffers`` into ``module`` in place (for checkpoints,
  ONNX export and evaluation with the unchanged torch code)."""
  for name, p in module.named_parameters():
    p.copy_(to_torch(params[name]))
  for name, b in module.named_buffers():
    if name in buffers:
      b.copy_(to_torch(buffers[name]).to(b.dtype))
