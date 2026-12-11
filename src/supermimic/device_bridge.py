"""Learner-device views of sim-owned objects, for running the simulator and the
learners on different devices (e.g. mjlab on ``cpu``, learners on ``mps``).

Added by Hongyi Hao, 2026, for the Apple Silicon port.

Everything here is the identity when the two devices already match, so a
single-device run (the CUDA path included) sees the very same objects as before.
"""

from __future__ import annotations

import copy
from typing import TypeVar

import torch

T = TypeVar("T")

_views: dict[tuple[int, str], object] = {}


def same_device(a: torch.device | str, b: torch.device | str) -> bool:
  """``cuda`` and ``cuda:0`` (or ``mps`` and ``mps:0``) name the same device."""
  a, b = torch.device(a), torch.device(b)
  if a.type != b.type:
    return False
  return a.index is None or b.index is None or a.index == b.index


def tensor_device(obj: object) -> torch.device | None:
  """The device of the first tensor attribute of ``obj``, if it has one."""
  for value in vars(obj).values():
    if isinstance(value, torch.Tensor):
      return value.device
  return None


def on_device(obj: T, device: torch.device | str) -> T:
  """``obj`` itself if its tensors are on ``device``, else a cached shallow copy
  whose tensor attributes (and those of nested plain objects that hold tensors,
  such as a ``MotionLoader``'s ``fk``) live on ``device``.

  Meant for read-only lookup tables (reference motion, FK constants). The view
  is a snapshot: in-place writes to the original after it is made do not reach it.
  """
  current = tensor_device(obj)
  if current is None or same_device(current, device):
    return obj
  key = (id(obj), str(torch.device(device)))
  view = _views.get(key)
  if view is None:
    view = copy.copy(obj)
    for name, value in vars(obj).items():
      if isinstance(value, torch.Tensor):
        setattr(view, name, value.to(device))
      elif hasattr(value, "__dict__") and tensor_device(value) is not None:
        setattr(view, name, on_device(value, device))
    # Keep ``obj`` alive so its id is not reused by another object.
    _views[key] = view
    view._device_bridge_source = obj  # type: ignore[attr-defined]
  return view  # type: ignore[return-value]
