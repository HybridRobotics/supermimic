"""The MLX runner's own pieces: the collection policy, checkpoints, its limits."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
import torch

from supermimic.mlx.bridge import ModelState, to_mx
from supermimic.mlx.models import MultiEncoderAE as MlxMultiEncoderAE
from supermimic.mlx.runner import MlxSuperMimicRunner
from supermimic.models import MultiEncoderAE, build_mlp
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from tests.mlx.helpers import (
  NUM_JOINTS,
  WmSetup,
  assert_close,
  assert_tree_close,
  make_start,
  make_wm_setup,
  record_rand,
  warm_normalizers,
)

BATCH = 16


def _actor(s: WmSetup) -> MultiEncoderAE:
  torch.manual_seed(0)
  actor = MultiEncoderAE(
    obs_dim=s.sensor_dim,
    action_dim=NUM_JOINTS,
    task_specs=s.task_specs,
    slot_mix={"motion": 0.75, "velocity": 0.25},
    latent_dim=16,
    hidden_dims=(32, 32, 32),
    latent_bc_weight=0.1,
    history_length=1,
  )
  warm_normalizers(actor, torch.Generator().manual_seed(1))
  return actor


def test_collection_policy_is_torchs(device, monkeypatch):
  s = make_wm_setup(velocity=True)
  actor = _actor(s)
  start = make_start(s, BATCH)
  states, times = start["state"], start["motion_time"]

  ref = SuperMimicRunner.__new__(SuperMimicRunner)
  ref.cfg = SuperMimicRunnerCfg()
  ref._representation, ref.motion = s.rep, s.env.motion
  ref._active_task_specs = s.task_specs
  draws = record_rand(monkeypatch)
  td = ref._build_sim_obs_td(
    s.rep.represent(states), s.rep.extract_aux_state(states), None, times, None
  )
  want = actor(td)
  monkeypatch.undo()

  runner = MlxSuperMimicRunner.__new__(MlxSuperMimicRunner)
  runner._mx_rep, runner._mx_wm_env = s.m_rep, s.m_env
  runner._mx_motion, runner._mx_actor = s.m_env.motion, MlxMultiEncoderAE(actor)
  state = ModelState.from_torch(actor)
  got, obs = runner._sim_policy(
    state.params,
    state.buffers,
    to_mx(states),
    to_mx(times, mx.int32),
    None,
    {"goal_velocity": to_mx(draws[0])},
  )
  assert_close(got, want)
  assert_tree_close(obs, dict(td.items()))


def test_checkpoints_hold_the_mlx_weights():
  s = make_wm_setup()
  actor, critic = _actor(s), build_mlp(4, (8, 8), 1)
  runner = MlxSuperMimicRunner.__new__(MlxSuperMimicRunner)
  modules = {"dynamics": s.dynamics, "actor": actor, "critic": critic}
  states = {}
  for name, module in modules.items():
    states[name] = ModelState.from_torch(module)
    states[name].params = {k: v * 1.5 + 0.1 for k, v in states[name].params.items()}
    states[name].buffers = {k: v * 2 for k, v in states[name].buffers.items()}
  runner._dynamics, runner._torch_actor, runner._torch_critic = modules.values()
  runner._dynamics_state, runner._actor_state, runner._critic_state = states.values()
  runner._sync_checkpoint_modules()
  for name, module in modules.items():
    want = states[name].params | states[name].buffers
    assert_tree_close(want, module.state_dict(), rtol=0.0)


def test_loaded_checkpoints_reach_mlx():
  """Resuming loads the torch modules; what MLX trains must follow, in place, since
  the learners hold the same ``ModelState`` objects."""
  s = make_wm_setup()
  modules = [s.dynamics, _actor(s), build_mlp(4, (8, 8), 1)]
  states = [ModelState.from_torch(module) for module in modules]
  runner = MlxSuperMimicRunner.__new__(MlxSuperMimicRunner)
  runner._dynamics, runner._torch_actor, runner._torch_critic = modules
  runner._dynamics_state, runner._actor_state, runner._critic_state = states
  with torch.no_grad():
    for module in modules:
      for p in module.parameters():
        p.mul_(1.5)
  runner._load_checkpoint_modules()
  assert [runner._dynamics_state, runner._actor_state, runner._critic_state] == states
  for module, state in zip(modules, states, strict=True):
    assert_tree_close(state.params | state.buffers, module.state_dict(), rtol=0.0)


def test_maxcoord_is_refused():
  cfg = SimpleNamespace(representation="maxcoord")
  with pytest.raises(NotImplementedError, match="gencoord"):
    MlxSuperMimicRunner(env=None, cfg=cfg, task_id="x")


def test_the_default_backend_is_torch():
  assert SuperMimicRunnerCfg().backend == "torch"
