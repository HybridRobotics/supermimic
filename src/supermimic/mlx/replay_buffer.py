"""The per-env circular replay buffer on MLX.

Added by Hongyi Hao, 2026. Mirrors ``supermimic.replay_buffer``: the same
windows with the same probabilities, as plain dicts of arrays.

Storage is ``(time, env, ...)``. Inserts run on MLX's CPU stream, where
``slice_update`` writes in place (about 0.06 ms); on the GPU it copies the whole
buffer each time. Memory is unified, so the GPU samples the same arrays. In-place
writes need nothing else to hold the buffer, so every sample is evaluated at once.
"""

from __future__ import annotations

import mlx.core as mx
import torch

from supermimic.replay_buffer import FieldSpec

Batch = dict[str, mx.array]

# Frame indices fit in 32 bits; MLX gathers are fastest with them.
_DTYPES = {torch.float32: mx.float32, torch.int64: mx.int32, torch.bool: mx.bool_}


class ReplayBuffer:
  def __init__(self, schema: dict[str, FieldSpec], buffer_size: int, num_envs: int):
    if not {"terminated", "truncated"} <= schema.keys():
      raise ValueError("schema needs 'terminated' and 'truncated'")
    self.buffer_size = buffer_size
    self.num_envs = num_envs
    self.num_transitions = 0
    self._step = 0
    self._storage: Batch = {}
    for name, spec in schema.items():
      tail = (spec.dim,) if spec.dim else ()
      self._storage[name] = mx.zeros(
        (buffer_size, num_envs, *tail), dtype=_DTYPES[spec.dtype]
      )
    mx.eval(self._storage)
    self._windows: dict[int, tuple[mx.array, mx.array]] = {}

  def insert(self, fields: Batch) -> None:
    if fields.keys() != self._storage.keys():
      raise ValueError("schema mismatch")
    mx.synchronize()  # a sample still on the GPU would hold the buffer
    start = mx.array([self._step])
    for name, value in fields.items():
      old = self._storage.pop(name)
      if value.shape != (self.num_envs, *old.shape[2:]):
        raise ValueError(f"{name}: got {value.shape}, want {old.shape[1:]}")
      row = value.astype(old.dtype)[None]
      self._storage[name] = mx.slice_update(old, row, start, axes=[0], stream=mx.cpu)
      del old  # the graph must own the only reference for an in-place write
    mx.eval(self._storage)
    self._step = (self._step + 1) % self.buffer_size
    self.num_transitions = min(self.buffer_size, self.num_transitions + 1)
    self._windows.clear()

  def sample(self, sequence_length: int, batch_size: int) -> Batch:
    """``(B, L)`` windows with no episode end before their last frame: a uniform
    env among those that have one, then a uniform window of that env."""
    L, B, T = sequence_length, batch_size, self.buffer_size
    if L > T:
      raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
    counts, total = self._valid_windows(L)
    env_idx, uniform = self._draw_window(total, B)
    k = (uniform * mx.take(total, env_idx).astype(mx.float32)).astype(mx.int32)
    # The k-th valid start age: searchsorted(counts[env], k, right=True).
    age = (mx.take(counts, env_idx, axis=1) <= k).astype(mx.int32).sum(0)
    ages = age[:, None] + mx.arange(L, dtype=mx.int32)
    return self._gather(self._slot(ages), env_idx[:, None])

  def sample_causal(
    self, sequence_length: int, batch_size: int
  ) -> tuple[Batch, mx.array]:
    """``(B, L)`` windows ending at a uniform frame, and the mask of their slots
    before the episode (or the buffer) starts, which repeat its first frame."""
    L, n = sequence_length, self.num_transitions
    if L > self.buffer_size:
      raise ValueError(f"sequence_length {L} exceeds buffer_size {self.buffer_size}")
    if n < 1:
      raise RuntimeError("sample_causal on empty buffer")
    env_idx, current = self._draw_frame(batch_size)
    current = current[:, None]
    ages = current + (mx.arange(L, dtype=mx.int32) - (L - 1))  # newest last
    flat = self._flat(self._slot(mx.maximum(ages, 0)), env_idx[:, None])
    ended = mx.take(self._ended().reshape(-1), flat)
    # In-episode: no stored episode end between the slot and the newest frame.
    ok = ((ages >= 0) & ~ended).astype(mx.int32)
    ok = mx.concatenate([ok[:, :-1], mx.ones_like(ok[:, -1:])], axis=1)
    reachable = mx.cummin(ok, axis=1, reverse=True).astype(mx.bool_)
    first = mx.where(reachable, ages, current).min(1, keepdims=True)
    slots = self._slot(mx.where(reachable, ages, first))
    padded = ~reachable
    window = self._gather(slots, env_idx[:, None])
    mx.eval(padded)
    return window, padded

  # -- random draws (the parity tests replace these) --------------------------

  def _draw_window(self, total: mx.array, batch: int) -> tuple[mx.array, mx.array]:
    logits = mx.where(total > 0, 0.0, -mx.inf)
    env_idx = mx.random.categorical(logits, num_samples=batch).astype(mx.int32)
    return env_idx, mx.random.uniform(shape=(batch,))

  def _draw_frame(self, batch: int) -> tuple[mx.array, mx.array]:
    return (
      mx.random.randint(0, self.num_envs, (batch,), dtype=mx.int32),
      mx.random.randint(0, self.num_transitions, (batch,), dtype=mx.int32),
    )

  # -- indexing ----------------------------------------------------------------

  def _ended(self) -> mx.array:
    return self._storage["terminated"] | self._storage["truncated"]

  def _slot(self, ages: mx.array) -> mx.array:
    """Storage slot of an age (0 = the oldest filled frame)."""
    full = self.num_transitions == self.buffer_size
    return (ages + (self._step if full else 0)) % self.buffer_size

  def _flat(self, slots: mx.array, env_idx: mx.array) -> mx.array:
    return slots * self.num_envs + env_idx

  def _gather(self, slots: mx.array, env_idx: mx.array) -> Batch:
    flat = self._flat(slots, env_idx)
    out = {}
    for name, data in self._storage.items():
      rows = data.reshape(self.buffer_size * self.num_envs, *data.shape[2:])
      out[name] = mx.take(rows, flat, axis=0)
    mx.eval(out)
    return out

  def _valid_windows(self, L: int) -> tuple[mx.array, mx.array]:
    """Running count ``(ages, E)`` of valid window starts and its total ``(E,)``;
    kept until the next insert, since an update samples many batches."""
    if L not in self._windows:
      n = self.num_transitions
      starts = n - L + 1
      if starts < 1:
        raise RuntimeError(f"no valid sequences L={L} n={n}")
      ages = mx.arange(n, dtype=mx.int32)
      ended = mx.take(self._ended(), self._slot(ages), axis=0).astype(mx.int32)
      before = mx.concatenate([mx.zeros_like(ended[:1]), mx.cumsum(ended, axis=0)])
      valid = before[L - 1 : L - 1 + starts] == before[:starts]
      counts = mx.cumsum(valid.astype(mx.int32), axis=0)
      total = counts[-1]
      if not mx.any(total > 0).item():
        raise RuntimeError(f"no valid sequences L={L} n={n}")
      mx.eval(counts, total)
      self._windows[L] = counts, total
    return self._windows[L]


def sample_start(buffer: ReplayBuffer, history_length: int, batch_size: int) -> Batch:
  """Start states for ``WorldModelEnv.reset``; with history, each also carries its
  ``sensor_window`` and ``pad_mask``."""
  if history_length == 1:
    return {k: v[:, 0] for k, v in buffer.sample(1, batch_size).items()}
  window, padded = buffer.sample_causal(history_length, batch_size)
  start = {k: v[:, -1] for k, v in window.items()}
  return start | {"sensor_window": window["actor_obs"], "pad_mask": padded}
