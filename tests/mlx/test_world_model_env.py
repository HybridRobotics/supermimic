"""The MLX representation, reward and world-model env against the torch ones."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv as TorchWorldModelEnv
from supermimic.mlx.bridge import module_state, to_mx
from supermimic.mlx.motion import Motion
from supermimic.mlx.representation import GenCoordRepresentation
from supermimic.mlx.world_model_env import max_step_reward
from tests.mlx.helpers import (
  NUM_JOINTS,
  assert_close,
  assert_tree_close,
  make_motion,
  make_start,
  make_torch_representation,
  make_wm_setup,
  random_full_state,
  record_rand,
  rel_err,
  replay_noise,
)


def test_represent_and_apply_prediction_gradients(device):
  gen = torch.Generator().manual_seed(0)
  rep = make_torch_representation()
  mrep = GenCoordRepresentation(rep)
  states = random_full_state(gen, 6, 4)  # (B, H, D)
  assert_close(mrep.represent(to_mx(states)), rep.represent(states))

  flat = states.reshape(24, -1)
  aux = rep.extract_aux_state(flat)
  rep_state = rep.represent(flat)
  pred = torch.randn(24, rep.prediction_dim, generator=gen) * 0.3
  targs = [t.clone().requires_grad_(True) for t in (aux, rep_state, pred)]
  want = rep.apply_prediction(*targs, rep.dt)
  weights = [torch.randn(w.shape, generator=gen) for w in want]
  sum((w * c).sum() for w, c in zip(want, weights, strict=True)).backward()

  margs = [to_mx(t) for t in (aux, rep_state, pred)]
  for g, w in zip(mrep.apply_prediction(*margs, mrep.dt), want, strict=True):
    assert_close(g, w)

  def loss(*xs):
    out = mrep.apply_prediction(*xs, mrep.dt)
    return sum((o * to_mx(c)).sum() for o, c in zip(out, weights, strict=True))

  for g, t in zip(mx.grad(loss, argnums=[0, 1, 2])(*margs), targs, strict=True):
    assert_close(g, t.grad)

  blocks, m_blocks = (
    rep.loss_blocks(rep_state, aux),
    mrep.loss_blocks(margs[1], margs[0]),
  )
  assert list(blocks) == list(m_blocks)  # the logged group order
  assert_tree_close(m_blocks, blocks)


def test_motion_tables_match_the_loader(device):
  motion = make_motion()
  mm = Motion(motion)
  frames = torch.arange(motion.time_step_total)
  for g, w in zip(mm.body_state(to_mx(frames)), motion.body_state(frames), strict=True):
    assert_close(g, w, rtol=0.0)
  assert [
    i for i, e in enumerate(mm.is_end.tolist()) if e
  ] == motion.motion_ends.tolist()
  assert mm.last_valid.tolist() == [36] * 37 + [89] * 54  # clamp at each clip's end


def test_goals_and_reward_with_gradients(device):
  gen = torch.Generator().manual_seed(1)
  rep, motion = make_torch_representation(), make_motion()
  mrep, mmotion = GenCoordRepresentation(rep), Motion(motion)
  batch = 90
  # Every frame, so the goal window is clamped at both clip ends. The states are
  # the reference plus noise: near tracking, where the reward is not flat zero.
  times = torch.arange(batch)
  ref_state = torch.cat(
    [
      motion.root_pos_w,
      motion.root_quat_w,
      motion.joint_pos,
      motion.root_lin_vel_w,
      motion.root_ang_vel_w,
      motion.joint_vel,
    ],
    -1,
  )
  states = ref_state + torch.randn(ref_state.shape, generator=gen) * 0.1
  states[:, 3:7] /= states[:, 3:7].norm(dim=-1, keepdim=True)
  aux = rep.extract_aux_state(states).clone().requires_grad_(True)
  rep_state = rep.represent(states).detach().clone().requires_grad_(True)
  action = torch.randn(batch, NUM_JOINTS, generator=gen).mul(0.2).requires_grad_(True)
  last = torch.randn(batch, NUM_JOINTS, generator=gen) * 0.2

  goals = rep.compute_wm_goal(motion, times, aux)
  reward = rep.compute_wm_reward_from_reference(
    rep_state, aux, rep.joint_state(rep_state), action, last, *motion.body_state(times)
  )
  w_goals = [torch.randn(g.shape, generator=gen) for g in goals]
  w_reward = torch.randn(batch, generator=gen)
  total = sum((g * w).sum() for g, w in zip(goals, w_goals, strict=True)) * 0.01
  (total + (reward * w_reward).sum()).backward()

  margs = [to_mx(t) for t in (aux, rep_state, action)]
  ref = mmotion.body_state(to_mx(times))

  def forward(a, r, u):
    return (
      mrep.compute_wm_goal(mmotion, to_mx(times, mx.int32), a),
      mrep.compute_wm_reward_from_reference(
        r, a, mrep.joint_state(r), u, to_mx(last), *ref
      ),
    )

  got_goals, got_reward = forward(*margs)
  for g, w in zip(got_goals, goals, strict=True):
    assert_close(g, w)
  assert_close(got_reward, reward)

  def loss(*xs):
    gs, rew = forward(*xs)
    total = sum((g * to_mx(w)).sum() for g, w in zip(gs, w_goals, strict=True)) * 0.01
    return total + (rew * to_mx(w_reward)).sum()

  for g, t in zip(
    mx.grad(loss, argnums=[0, 1, 2])(*margs), (aux, rep_state, action), strict=True
  ):
    assert_close(g, t.grad)


CONFIGS = {
  "rep_state": dict(velocity=False),
  "velocity": dict(velocity=True),
  "proprio-history": dict(velocity=True, obs_mode="proprio", history_length=3),
}


@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_rollout_matches_step_by_step(device, config, monkeypatch):
  """A 12-step imagined rollout with fixed actions and the same noise draws:
  every observation, reward and termination probability, at every step."""
  s = make_wm_setup(**CONFIGS[config])
  batch, steps = 32, 12
  start = make_start(s, batch)
  gen = torch.Generator().manual_seed(5)
  actions = torch.randn(steps, batch, NUM_JOINTS, generator=gen) * 0.3

  draws = record_rand(monkeypatch)
  trace = []
  with torch.no_grad():
    obs = s.env.reset(TensorDict(start, batch_size=[batch]))
    trace.append((obs, None, None))
    for a in actions:
      trace.append(s.env.step(a))
  monkeypatch.undo()

  noise = replay_noise(s, draws, steps)
  dyn = module_state(s.dynamics)
  state, m_obs = s.m_env.reset({k: to_mx(v) for k, v in start.items()}, noise[0])
  m_trace = [(m_obs, None, None)]
  for t, a in enumerate(actions):
    state, m_obs, rew, term = s.m_env.step(*dyn, state, to_mx(a), noise[t + 1])
    m_trace.append((m_obs, rew, term))

  worst = 0.0
  for (obs, rew, term), (m_obs, m_rew, m_term) in zip(trace, m_trace, strict=True):
    assert set(m_obs) == set(obs.keys())
    for k in m_obs:
      worst = max(worst, rel_err(m_obs[k], obs[k]))
    if rew is not None:
      worst = max(worst, rel_err(m_rew, rew), rel_err(m_term, term))
  print(f"{config} {device}: worst relative error {worst:.2e}")
  assert worst <= 1e-5
  # The clips end inside the rollout, so the hold-at-clip-end branch ran.
  assert s.env.motion_times.tolist() == state["motion_times"].tolist()


def test_termination_cfg_and_reward_ceiling():
  s = make_wm_setup(velocity=False)
  term = s.m_env.termination
  assert isinstance(s.env, TorchWorldModelEnv)
  assert term.anchor_index == s.env._anchor_index
  assert term.anchor_pos_threshold == s.env._anchor_pos_threshold
  assert term.anchor_ori_threshold == s.env._anchor_ori_threshold
  env = SimpleNamespace(
    unwrapped=SimpleNamespace(step_dt=0.02),
    cfg=SimpleNamespace(
      rewards={"a": SimpleNamespace(weight=1.5), "b": SimpleNamespace(weight=-9.0)}
    ),
  )
  assert max_step_reward(env) == pytest.approx(0.03)
