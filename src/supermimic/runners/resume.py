"""Stopping a training run and continuing it later.

Added by Hongyi Hao, 2026. Next to its checkpoints a run keeps ``resume.pt``: the
weights, the optimizers' state and the step count. The replay buffer is not in it
(gigabytes at full size); a resumed run refills it before it trains.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any

import torch

RESUME_FILE = "resume.pt"


def save_resume_state(log_dir: Path, state: dict[str, Any]) -> None:
  """Replace ``resume.pt`` in one step, so a crash mid-save keeps the old one."""
  tmp = log_dir / f"{RESUME_FILE}.tmp"
  torch.save(state, tmp)
  os.replace(tmp, log_dir / RESUME_FILE)


def load_resume_state(log_dir: Path) -> dict[str, Any]:
  # On the CPU: the sampler's float64 state cannot be loaded onto MPS.
  return torch.load(log_dir / RESUME_FILE, map_location="cpu")


def load_optimizer_state(optimizer: Any, saved: dict[str, Any]) -> None:
  """Load ``saved`` but keep the optimizer's own learning rate, so a resumed run
  can change it."""
  groups = getattr(optimizer, "param_groups", [])
  lrs = [group["lr"] for group in groups]
  optimizer.load_state_dict(saved)
  for group, lr in zip(getattr(optimizer, "param_groups", []), lrs, strict=True):
    group["lr"] = lr


def drop_rows_from(metrics_path: Path, it: int) -> None:
  """Drop the rows logged after the save a run resumes from; it logs them again."""
  if not metrics_path.exists():
    return
  kept = []
  for line in metrics_path.read_text().splitlines(keepends=True):
    try:
      row = json.loads(line)
    except json.JSONDecodeError:  # cut short by a crash
      continue
    if row["it"] < it:
      kept.append(line)
  tmp = metrics_path.with_suffix(".tmp")
  tmp.write_text("".join(kept))
  os.replace(tmp, metrics_path)


class StopRequest:
  """Turns the first Ctrl-C (or ``kill``) into ``requested``, which the training
  loop checks after each step to save and stop. A later one stops at once."""

  def __init__(self) -> None:
    self.requested = False
    self._time = 0.0
    signals = (signal.SIGINT, signal.SIGTERM)
    self._previous = {s: signal.signal(s, self._handle) for s in signals}

  def _handle(self, signum: int, frame: Any) -> None:
    del frame
    if self.requested:
      # A launcher may pass on the Ctrl-C that the terminal also sent here.
      if time.monotonic() - self._time > 1.0:
        self.restore()
        signal.raise_signal(signum)
      return
    self.requested, self._time = True, time.monotonic()
    # Not print(): the signal may have interrupted one.
    os.write(2, b"\n[INFO] Saving and stopping (Ctrl-C again: stop without saving)\n")

  def restore(self) -> None:
    for s, handler in self._previous.items():
      signal.signal(s, handler)
