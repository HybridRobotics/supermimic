"""Stopping a training run and resuming it."""

from __future__ import annotations

import json
import os
import signal
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from supermimic.learners.learner_utils import _optimize_step, build_optimizers
from supermimic.runners.local_run import save_run_config
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.runners.resume import (
  RESUME_FILE,
  StopRequest,
  drop_rows_from,
  load_optimizer_state,
  load_resume_state,
  save_resume_state,
)
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train import TrainConfig

TASK = "SuperMimic-GenCoord-G1"


def _mlp(seed: int) -> nn.Sequential:
  torch.manual_seed(seed)
  return nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 8), nn.Linear(8, 1))


def _train(model: nn.Module, optimizers: list, seed: int) -> None:
  x = torch.randn(16, 4, generator=torch.Generator().manual_seed(seed))
  _optimize_step(optimizers, model(x).square().mean(), list(model.parameters()), 1.0)


class _FakeWorldModel:
  def __init__(self, dynamics: nn.Module):
    self.dynamics = dynamics

  def bundle(self) -> dict:
    return {"dynamics": self.dynamics.state_dict()}

  def load_bundle(self, bundle: dict) -> None:
    self.dynamics.load_state_dict(bundle["dynamics"])


def _runner(seed: int, lr: float = 1e-2) -> SuperMimicRunner:
  """A runner with small models and everything else that a resumed run restores."""
  runner = SuperMimicRunner.__new__(SuperMimicRunner)
  runner.cfg = SuperMimicRunnerCfg()
  dynamics, actor = _mlp(seed), _mlp(seed + 1)
  runner._wm = _FakeWorldModel(dynamics)
  runner.world_model_learner = SimpleNamespace(
    optimizers=build_optimizers([dynamics], lr)
  )
  runner.policy_learner = SimpleNamespace(
    actor=actor, actor_optimizers=build_optimizers([actor], lr)
  )
  runner._sampler = ReturnSampler(ReturnSamplerCfg(), 5, 100, 2, 1.0)
  runner.logger = SimpleNamespace(tot_timesteps=0, tot_time=0.0)
  return runner


def _train_runner(runner: SuperMimicRunner, seed: int) -> None:
  _train(runner._wm.dynamics, runner.world_model_learner.optimizers, seed)
  _train(runner.policy_learner.actor, runner.policy_learner.actor_optimizers, seed)


def _weights(runner: SuperMimicRunner) -> list[torch.Tensor]:
  models = runner._wm.dynamics, runner.policy_learner.actor
  return [p for model in models for p in model.parameters()]


def test_a_resumed_run_trains_as_if_it_had_not_stopped(tmp_path):
  run = _runner(seed=0)
  for seed in range(3):
    _train_runner(run, seed)
  run._sampler.value[:] = torch.arange(5.0)
  run._sampler.effort[:] = 0.25
  run.logger.tot_timesteps, run.logger.tot_time = 768, 12.5
  save_resume_state(tmp_path, run._resume_state(step=3, log_count=1))

  resumed = _runner(seed=7)
  state = load_resume_state(tmp_path)
  assert (state["step"], state["log_count"]) == (3, 1)
  resumed._load_resume_state(state)
  for seed in range(3, 6):
    _train_runner(run, seed)
    _train_runner(resumed, seed)
  for got, want in zip(_weights(resumed), _weights(run), strict=True):
    assert torch.equal(got, want)
  assert torch.equal(resumed._sampler.value, torch.arange(5.0))
  assert torch.equal(resumed._sampler.effort, run._sampler.effort)
  assert resumed._sampler.effort.dtype == torch.float64
  assert (resumed.logger.tot_timesteps, resumed.logger.tot_time) == (768, 12.5)


def test_another_backend_is_refused():
  run = _runner(seed=0)
  state = run._resume_state(step=0, log_count=0) | {"backend": "mlx"}
  with pytest.raises(ValueError, match="mlx backend"):
    run._load_resume_state(state)


def test_the_resumed_runs_learning_rate_wins():
  old, new = _runner(seed=0, lr=1e-2), _runner(seed=0, lr=1e-4)
  _train_runner(old, 0)
  pairs = zip(
    new.policy_learner.actor_optimizers,
    old.policy_learner.actor_optimizers,
    strict=True,
  )
  for optimizer, saved in pairs:
    load_optimizer_state(optimizer, saved.state_dict())
    assert [float(g["lr"]) for g in optimizer.param_groups] == pytest.approx([1e-4])
    assert optimizer.state


def test_a_failed_save_keeps_the_previous_one(tmp_path):
  save_resume_state(tmp_path, {"step": 1})
  with pytest.raises(Exception, match="local object"):  # it cannot be pickled
    save_resume_state(tmp_path, {"step": lambda: 2})
  assert load_resume_state(tmp_path) == {"step": 1}


def test_rows_after_the_save_are_dropped(tmp_path):
  path = tmp_path / "metrics.jsonl"
  drop_rows_from(path, 2)  # no metrics yet
  rows = "".join(json.dumps({"it": it}) + "\n" for it in range(4))
  path.write_text(rows + '{"it": 4, "Lo')  # cut short by a crash
  drop_rows_from(path, 2)
  assert [json.loads(x)["it"] for x in path.read_text().splitlines()] == [0, 1]


def test_the_first_ctrl_c_asks_and_a_later_one_interrupts():
  before = signal.getsignal(signal.SIGINT)
  stop = StopRequest()
  try:
    assert not stop.requested
    for _ in range(2):  # the same key press, delivered twice
      os.kill(os.getpid(), signal.SIGINT)
      assert stop.requested
    stop._time -= 2.0
    with pytest.raises(KeyboardInterrupt):
      os.kill(os.getpid(), signal.SIGINT)
  finally:
    stop.restore()
  assert signal.getsignal(signal.SIGINT) is before


def test_kill_also_asks():
  stop = StopRequest()
  try:
    os.kill(os.getpid(), signal.SIGTERM)
    assert stop.requested
  finally:
    stop.restore()


def test_the_buffer_is_refilled_to_what_the_run_had():
  steps = []
  ages, logged_ages = torch.zeros(64, dtype=torch.long), torch.zeros(64)
  runner = SimpleNamespace(
    cfg=SimpleNamespace(buffer_size=10),
    env=SimpleNamespace(episode_length_buf=ages, max_episode_length=500),
    logger=SimpleNamespace(cur_episode_length=logged_ages),
    step=lambda: steps.append(1) or 4,
  )
  assert SuperMimicRunner._refill_buffer(runner, 0) == 0
  assert not ages.any()  # a fresh run starts as it always did
  assert SuperMimicRunner._refill_buffer(runner, 3) == 12
  assert SuperMimicRunner._refill_buffer(runner, 500) == 40
  assert len(steps) == 13
  assert len(ages.unique()) > 32 and ages.max() < 500
  assert torch.equal(ages, logged_ages.long())


def test_a_resumed_runs_settings_are_the_saved_ones(tmp_path):
  cfg = SuperMimicRunnerCfg(actor_hidden_dims=(8, 4), wandb_run_path="a/b/c")
  settings = dict(num_envs=64, seed=3, device="mps", sim_device="cpu")
  save_run_config(tmp_path, TASK, asdict(cfg), ["a.npz", "b.npz"], **settings)
  with pytest.raises(SystemExit, match=RESUME_FILE):
    TrainConfig.from_run(TASK, str(tmp_path))
  (tmp_path / RESUME_FILE).touch()
  loaded = TrainConfig.from_run(TASK, str(tmp_path))
  assert loaded.runner.actor_hidden_dims == (8, 4)
  assert loaded.runner.wandb_run_path is None
  assert (loaded.num_envs, loaded.env.seed) == (64, 3)
  assert (loaded.device, loaded.sim_device) == ("mps", "cpu")
  assert loaded.motion_file == "a.npz,b.npz"
  with pytest.raises(SystemExit, match="is a run of"):
    TrainConfig.from_run("SuperMimic-MaxCoord-G1", str(tmp_path))
