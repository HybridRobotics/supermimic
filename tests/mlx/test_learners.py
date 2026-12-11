"""The MLX learners against the torch ones: losses, gradients, whole updates."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import pytest
import torch
from tensordict import TensorDict

import supermimic.learners.policy_learner as torch_policy
from supermimic.learners.learner_utils import _optimize_step
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.mlx import learners as ml
from supermimic.mlx.bridge import ModelState, to_mx
from supermimic.mlx.models import MultiEncoderAE as MlxMultiEncoderAE
from supermimic.models import MultiEncoderAE, build_mlp
from tests.mlx.helpers import (
  NUM_JOINTS,
  SIM_CTX_DIM,
  WmSetup,
  assert_close,
  assert_tree_close,
  make_dynamics,
  make_start,
  make_torch_representation,
  make_wm_setup,
  random_full_state,
  record_rand,
  rel_err,
  replay_noise,
  warm_normalizers,
)

# The weights after an update meet 1e-5; the weight *changes* are held to 1e-3.
# Adam's first step is lr * g / (|g| + 1e-8), so an element whose gradient is below
# that 1e-8 turns rounding in g into a different step. Measured: one or two such
# elements (|g| of 3e-9 to 6e-9) make >99% of a layer's squared difference, at most
# 7e-4; the elements with |g| > 1e-6 agree to 1e-6.
UPDATE_RTOL = 1e-3

# ---------------------------------------------------------------------------
# World model
# ---------------------------------------------------------------------------

WM_CFG = WorldModelLearnerCfg(num_batches=3, batch_size=32, horizon=8)


def _wm_batches() -> list[dict[str, torch.Tensor]]:
  gen = torch.Generator().manual_seed(21)
  shape = WM_CFG.batch_size, WM_CFG.horizon
  return [
    {
      "state": random_full_state(gen, *shape),
      "action": torch.randn(*shape, NUM_JOINTS, generator=gen) * 0.3,
      "sim_ctx": torch.rand(*shape, SIM_CTX_DIM, generator=gen),
    }
    for _ in range(WM_CFG.num_batches)
  ]


def _wm_learners():
  rep = make_torch_representation()
  dyn = make_dynamics(rep)
  learner = WorldModelLearner(dyn, rep, WM_CFG, muon_ns_fp32=True)
  m_dyn = ModelState.from_torch(dyn)
  m_rep = ml.GenCoordRepresentation(rep)
  return dyn, learner, ml.WorldModelLearner(m_dyn, m_rep, WM_CFG)


def test_wm_loss_and_gradients(device):
  dyn, learner, m_learner = _wm_learners()
  batch = _wm_batches()[0]
  dyn.requires_grad_(True)
  rep = learner.representation
  all_rep, all_aux = (
    rep.represent(batch["state"]),
    rep.extract_aux_state(batch["state"]),
  )
  pred = learner._rollout(
    all_rep[:, 0], batch["action"], all_aux[:, 0], batch["sim_ctx"][:, 0]
  )
  loss, mse = learner._compute_losses(*pred, all_rep[:, 1:], all_aux[:, 1:])
  loss.backward()

  m_batch = {k: to_mx(v) for k, v in batch.items()}
  (got, got_mse), grads = mx.value_and_grad(m_learner._loss)(
    m_learner.dynamics.params, m_learner.dynamics.buffers, m_batch
  )
  assert_close(got, loss)
  assert_close(got_mse, mse)
  want = {k: p.grad for k, p in dyn.named_parameters()}
  assert_tree_close(grads, want)


def test_wm_update(device):
  """``update`` end to end: 3 optimizer steps, the logs and the new weights."""
  dyn, learner, m_learner = _wm_learners()
  start = {k: p.detach().clone() for k, p in dyn.named_parameters()}
  batches = _wm_batches()
  shape = [WM_CFG.batch_size, WM_CFG.horizon]
  logs = learner.update([TensorDict(b, batch_size=shape) for b in batches])
  m_logs = m_learner.update([{k: to_mx(v) for k, v in b.items()} for b in batches])
  assert list(m_logs) == list(logs)
  assert_tree_close(m_logs, logs)
  params = m_learner.dynamics.params
  want = {k: p.detach() for k, p in dyn.named_parameters()}
  assert_tree_close(params, want)
  for k in want:
    err = rel_err(params[k] - to_mx(start[k]), want[k] - start[k])
    assert err < UPDATE_RTOL, f"{k} update: {err:.1e}"


def test_wm_update_normalization(device):
  dyn, learner, m_learner = _wm_learners()
  batch = _wm_batches()[0]
  states, actions = batch["state"][:, 0], batch["action"][:, 0]
  learner.update_normalization(states, actions)
  m_learner.update_normalization(to_mx(states), to_mx(actions))
  assert_tree_close(m_learner.dynamics.buffers, dict(dyn.named_buffers()))


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

BATCH = 24
CONFIGS = {
  "rep_state": dict(velocity=False),
  "mixed-slots": dict(velocity=True),
  "proprio-history": dict(velocity=True, obs_mode="proprio", history_length=3),
}


@dataclass
class PolicySetup:
  wm: WmSetup
  actor: MultiEncoderAE
  critic: torch.nn.Module
  learner: BpttPolicyLearner
  m_learner: ml.BpttPolicyLearner


def _policy_setup(
  config: str, cfg: BpttPolicyLearnerCfg, grad_checkpoint: bool = False
) -> PolicySetup:
  kw = CONFIGS[config]
  s = make_wm_setup(**kw)
  mix = 0.75 if kw["velocity"] else 1.0
  torch.manual_seed(31)
  actor = MultiEncoderAE(
    obs_dim=s.sensor_dim,
    action_dim=NUM_JOINTS,
    task_specs=s.task_specs,
    slot_mix={"motion": mix, "velocity": 1.0 - mix},
    latent_dim=16,
    hidden_dims=(64, 64, 64),
    latent_bc_weight=0.1,
    history_length=s.m_env.history_length,
  )
  warm_normalizers(actor, torch.Generator().manual_seed(32))
  goal_dim = s.task_specs[0].goal_dim + 30  # wm_goal also carries rel_pos
  critic = build_mlp(s.rep.rep_state_dim + goal_dim + SIM_CTX_DIM, (32, 32, 32), 1)

  m_actor = MlxMultiEncoderAE(actor)
  a_state, dyn = ModelState.from_torch(actor), ModelState.from_torch(s.dynamics)
  if isinstance(cfg, ActorCriticPolicyLearnerCfg):
    learner = ActorCriticPolicyLearner(actor, critic, s.env, cfg, muon_ns_fp32=True)
    m_learner = ml.ActorCriticPolicyLearner(
      m_actor,
      a_state,
      ModelState.from_torch(critic),
      dyn,
      s.m_env,
      cfg,
      grad_checkpoint,
    )
  else:
    learner = BpttPolicyLearner(actor, s.env, cfg, muon_ns_fp32=True)
    m_learner = ml.BpttPolicyLearner(
      m_actor, a_state, dyn, s.m_env, cfg, grad_checkpoint
    )
  return PolicySetup(s, actor, critic, learner, m_learner)


def _cfg(learner: str, horizon: int, **kw) -> BpttPolicyLearnerCfg:
  cls = (
    ActorCriticPolicyLearnerCfg if learner == "actor-critic" else BpttPolicyLearnerCfg
  )
  return cls(batch_size=BATCH, horizon=horizon, num_batches=1, **kw)


def _torch_update(p: PolicySetup, start: dict, monkeypatch) -> dict:
  """Run the torch ``update``, catching the actor's loss and raw gradient, the
  noise it drew and the critic's shuffle."""
  caught: dict = {}

  real_clip = torch.nn.utils.clip_grad_norm_

  def optimize_step(optimizers, loss, *args, **kw):
    caught.setdefault("loss", loss.detach().clone())  # the first is the actor's
    return _optimize_step(optimizers, loss, *args, **kw)

  def clip_grad_norm(params, *args, **kw):
    params = list(params)
    if "grads" not in caught:
      caught["grads"] = {
        k: v.grad.clone() for k, v in p.actor.named_parameters() if v.grad is not None
      }
    return real_clip(params, *args, **kw)

  real_randperm = torch.randperm

  def randperm(*args, **kw):
    caught["perm"] = real_randperm(*args, **kw)
    return caught["perm"]

  with monkeypatch.context() as m:
    m.setattr(torch_policy, "_optimize_step", optimize_step)
    m.setattr(torch.nn.utils, "clip_grad_norm_", clip_grad_norm)
    m.setattr(torch, "randperm", randperm)
    caught["draws"] = record_rand(m)
    caught["logs"] = p.learner.update([TensorDict(start, batch_size=[BATCH])])
  return caught


@pytest.mark.parametrize("checkpoint", [False, True], ids=["stored", "recomputed"])
@pytest.mark.parametrize("masking", [True, False], ids=["masked", "unmasked"])
@pytest.mark.parametrize("horizon", [4, 32])
@pytest.mark.parametrize("learner", ["bptt", "actor-critic"])
@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_policy_loss_and_gradients(
  device, config, learner, horizon, masking, checkpoint, monkeypatch
):
  cfg = _cfg(learner, horizon, survival_masking=masking)
  p = _policy_setup(config, cfg, checkpoint)
  start = make_start(p.wm, BATCH)
  want = _torch_update(p, start, monkeypatch)

  noise = replay_noise(p.wm, want["draws"], horizon)
  m = p.m_learner
  (loss, *_), grads = mx.value_and_grad(m._actor_loss)(
    m.actor_state.params, m._frozen(), {k: to_mx(v) for k, v in start.items()}, noise
  )
  assert_close(loss, want["loss"])
  active = m.actor.active_param_keys(grads, BATCH)
  assert_tree_close({k: grads[k] for k in active}, want["grads"])


@pytest.mark.parametrize("checkpoint", [False, True], ids=["stored", "recomputed"])
@pytest.mark.parametrize("learner", ["bptt", "actor-critic"])
@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_policy_update(device, config, learner, checkpoint, monkeypatch):
  """``update`` end to end, compiled: the logs, the actor after its step and the
  critic after its 20."""
  p = _policy_setup(config, _cfg(learner, 16), checkpoint)
  models = {"actor": p.actor, "critic": p.critic}
  before = {
    n: {k: v.detach().clone() for k, v in m.named_parameters()}
    for n, m in models.items()
  }
  start = make_start(p.wm, BATCH)
  want = _torch_update(p, start, monkeypatch)

  noise = replay_noise(p.wm, want["draws"], 16)
  m = p.m_learner
  monkeypatch.setattr(m.wm_env, "draw_noise", lambda *a: noise)
  if learner == "actor-critic":
    monkeypatch.setattr(m, "_draw_permutation", lambda n: to_mx(want["perm"], mx.int32))
  logs = m.update([{k: to_mx(v) for k, v in start.items()}])

  assert_tree_close(logs, want["logs"])
  trained = {"actor": m.actor_state.params}
  if learner == "actor-critic":
    trained["critic"] = m.critic_state.params
  for name, params in trained.items():
    new = {k: v.detach() for k, v in models[name].named_parameters()}
    assert_tree_close(params, new)
    for k in new:
      err = rel_err(params[k] - to_mx(before[name][k]), new[k] - before[name][k])
      assert err < UPDATE_RTOL, f"{name} {k} update: {err:.1e}"


def test_unused_encoder_is_left_alone(monkeypatch):
  """With an empty velocity slot torch never touches that encoder (not even
  Muon's weight decay); neither may MLX."""
  p = _policy_setup("rep_state", _cfg("bptt", 2))
  m = p.m_learner
  before = dict(m.actor_state.params)
  m.update([{k: to_mx(v) for k, v in make_start(p.wm, BATCH).items()}])
  for k, v in m.actor_state.params.items():
    assert mx.array_equal(v, before[k]) == k.startswith("encoders.velocity."), k


def test_compiled_steps_see_new_buffers():
  """A normalizer update between two updates must reach the compiled step, which
  would otherwise keep the statistics it was traced with."""
  p = _policy_setup("rep_state", _cfg("bptt", 2))
  m = p.m_learner
  start = {k: to_mx(v) for k, v in make_start(p.wm, BATCH).items()}
  noise = m.wm_env.draw_noise(BATCH, m.actor.obs_dim, 2)

  def reward():
    state, opt = m.actor_state, m.actor_optimizers
    args = opt.state, opt.next_scalars(), m._frozen(), start, noise
    return m._actor_step(state.params, *args)[3][1].item()

  first = reward()
  assert reward() == first
  m.actor_state.buffers["obs_normalizer._mean"] += 1.0
  assert reward() != first
