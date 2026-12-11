"""The MLX replay buffer against the torch one: the same random draws must give
exactly the same windows."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import sample_start as torch_sample_start
from supermimic.mlx.bridge import to_mx
from supermimic.mlx.replay_buffer import ReplayBuffer, sample_start
from supermimic.replay_buffer import FieldSpec
from supermimic.replay_buffer import ReplayBuffer as TorchReplayBuffer

T, E, B = 24, 7, 400
SCHEMA = {
  "state": FieldSpec(2),
  "actor_obs": FieldSpec(3),
  "motion_time": FieldSpec(dtype=torch.long),
  "terminated": FieldSpec(dtype=torch.bool),
  "truncated": FieldSpec(dtype=torch.bool),
}


def _buffers(inserts: int, done_rate: float = 0.12):
  gen = torch.Generator().manual_seed(inserts)
  ref, buf = TorchReplayBuffer(SCHEMA, T, E), ReplayBuffer(SCHEMA, T, E)
  for step in range(inserts):
    ended = torch.rand(E, generator=gen) < done_rate
    by_time = torch.rand(E, generator=gen) < 0.5
    fields = {
      # (env, step) names every frame, so a wrong index cannot pass unseen.
      "state": torch.stack([torch.arange(E), torch.full((E,), step)], -1).float(),
      "actor_obs": torch.randn(E, 3, generator=gen),
      "motion_time": torch.arange(E) * 1000 + step,
      "terminated": ended & ~by_time,
      "truncated": ended & by_time,
    }
    ref.insert(TensorDict(fields, batch_size=[E]))
    buf.insert({k: to_mx(v) for k, v in fields.items()})
  return ref, buf


def _record(monkeypatch, *names: str) -> dict[str, list[torch.Tensor]]:
  caught: dict[str, list[torch.Tensor]] = {n: [] for n in names}
  for name in names:
    real = getattr(torch, name)

    def wrapped(*args, _real=real, _name=name, **kw):
      caught[_name].append(_real(*args, **kw))
      return caught[_name][-1]

    monkeypatch.setattr(torch, name, wrapped)
  return caught


def _assert_same(got: dict, want: TensorDict) -> None:
  assert set(got) == set(want.keys())
  for k, v in want.items():
    np.testing.assert_array_equal(np.array(got[k]), v.numpy(), err_msg=k)


# Part full, exactly full, and wrapped around.
@pytest.mark.parametrize("inserts", [9, T, T + 13])
@pytest.mark.parametrize("length", [1, 4, 8])
def test_sample_is_torchs(device, inserts, length, monkeypatch):
  ref, buf = _buffers(inserts)
  draws = _record(monkeypatch, "multinomial", "rand")
  want = ref.sample(length, B)
  monkeypatch.setattr(
    buf,
    "_draw_window",
    lambda *a: (to_mx(draws["multinomial"][0], mx.int32), to_mx(draws["rand"][0])),
  )
  _assert_same(buf.sample(length, B), want)


@pytest.mark.parametrize("inserts", [1, 9, T, T + 13])
@pytest.mark.parametrize("length", [2, 6])
def test_sample_start_with_history_is_torchs(device, inserts, length, monkeypatch):
  ref, buf = _buffers(inserts)
  draws = _record(monkeypatch, "randint")
  want = torch_sample_start(ref, length, B)
  monkeypatch.setattr(
    buf, "_draw_frame", lambda *a: tuple(to_mx(d, mx.int32) for d in draws["randint"])
  )
  _assert_same(sample_start(buf, length, B), want)


def test_own_draws_are_uniform_over_valid_windows(device):
  """Without injected draws: no window crosses an episode end, and every valid one
  turns up about equally often within its env."""
  mx.random.seed(0)
  _, buf = _buffers(T + 5)
  L = 3
  got = buf.sample(L, 40_000)
  ended = np.array(got["terminated"] | got["truncated"])
  assert not ended[:, :-1].any()
  states = np.array(got["state"])
  assert (np.diff(states[..., 1], axis=1) == 1).all()
  env0 = states[states[:, 0, 0] == 0][:, 0, 1]
  _, counts = np.unique(env0, return_counts=True)
  assert len(counts) == buf._valid_windows(L)[1][0].item()
  assert counts.min() > 0.7 * counts.mean()


def test_insert_is_in_place():
  _, buf = _buffers(2)
  before = mx.get_active_memory()
  big = ReplayBuffer(
    {
      "state": FieldSpec(64),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    },
    200,
    512,
  )
  size = mx.get_active_memory() - before
  row = {
    "state": mx.ones((512, 64)),
    "terminated": mx.zeros(512, dtype=mx.bool_),
    "truncated": mx.zeros(512, dtype=mx.bool_),
  }
  mx.eval(row)
  mx.reset_peak_memory()
  start = mx.get_active_memory()
  for _ in range(5):
    big.insert(row)
    big.sample(1, 16)
  assert mx.get_peak_memory() - start < 0.2 * size


def test_errors():
  buf = ReplayBuffer(SCHEMA, T, E)
  with pytest.raises(RuntimeError, match="empty"):
    buf.sample_causal(2, 4)
  with pytest.raises(RuntimeError, match="no valid"):
    buf.sample(2, 4)
  with pytest.raises(ValueError, match="exceeds"):
    buf.sample(T + 1, 4)
  with pytest.raises(ValueError, match="schema"):
    buf.insert({"state": mx.zeros((E, 2))})
