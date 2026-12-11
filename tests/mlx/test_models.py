"""MLX models against ``supermimic.models``: forwards, gradients, normalizers."""

from __future__ import annotations

import mlx.core as mx
import pytest
import torch
from tensordict import TensorDict

from supermimic.learners.learner_utils import build_optimizers
from supermimic.mlx import models as mm
from supermimic.mlx.bridge import load_module_state, module_state, to_mx, to_torch
from supermimic.mlx.representation import GenCoordRepresentation
from supermimic.models import (
  Dynamics,
  MultiEncoderAE,
  _CudaGraphNormalization,
  build_mlp,
)
from supermimic.tasks.task_spec import TaskSpec
from tests.mlx.helpers import (
  NUM_JOINTS,
  assert_close,
  assert_tree_close,
  make_torch_representation,
  random_full_state,
)


def _torch_grads(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  return {k: p.grad for k, p in module.named_parameters() if p.grad is not None}


def _warm_normalizers(module: torch.nn.Module, gen: torch.Generator) -> None:
  """Give every normalizer non-trivial statistics."""
  for norm in module.modules():
    if isinstance(norm, _CudaGraphNormalization):
      norm.train()
      dim = norm._mean.shape[-1]
      for _ in range(3):
        norm.update(torch.randn(50, dim, generator=gen) * 2 + 0.5)
      norm.eval()


@pytest.mark.parametrize("dims", [(6, (32, 16), 5), (90, (2048, 2048, 2048), 35)])
def test_mlp_forward_and_gradients(device, dims):
  torch.manual_seed(0)
  in_dim, hidden, out_dim = dims
  net = build_mlp(in_dim, hidden, out_dim)
  x = torch.randn(256, in_dim)
  w = torch.randn(256, out_dim)
  (net(x) * w).sum().backward()

  params, _ = module_state(net)
  assert_close(mm.mlp(params, "", to_mx(x)), net(x))

  def loss(p):
    return (mm.mlp(p, "", to_mx(x)) * to_mx(w)).sum()

  assert_tree_close(mx.grad(loss)(params), _torch_grads(net))


def test_normalizer_forward_and_updates(device):
  gen = torch.Generator().manual_seed(1)
  norm = _CudaGraphNormalization(7)
  norm.train()
  buffers = {f"n.{k}": to_mx(v) for k, v in norm.state_dict().items()}
  for i in range(4):
    x = torch.randn(100 + i, 7, generator=gen) * (i + 1) + 3.0
    norm.update(x)
    buffers = mm.normalizer_update(buffers, "n", to_mx(x))
    for k, v in norm.state_dict().items():
      assert_close(buffers[f"n.{k}"], v, what=k)
  y = torch.randn(20, 7, generator=gen)
  assert_close(mm.normalize(buffers, "n", to_mx(y)), norm(y))


def _dynamics(gen: torch.Generator):
  torch.manual_seed(2)
  rep = make_torch_representation()
  num_actions, ctx = NUM_JOINTS, 3
  scale = torch.rand(1, num_actions, generator=gen) + 0.2
  offset = torch.randn(1, num_actions, generator=gen) * 0.1
  dyn = Dynamics(rep, num_actions, ctx, scale, offset, hidden_dims=(64, 64))
  _warm_normalizers(dyn, gen)
  return rep, dyn


def test_dynamics_forward_and_gradients(device):
  gen = torch.Generator().manual_seed(3)
  rep, dyn = _dynamics(gen)
  states = random_full_state(gen, 128)
  rep_state, aux = rep.represent(states), rep.extract_aux_state(states)
  action = torch.randn(128, NUM_JOINTS, generator=gen) * 0.5
  sim_ctx = torch.rand(128, 3, generator=gen)
  w_aux, w_rep = (
    torch.randn(128, 7, generator=gen),
    torch.randn(128, rep.rep_state_dim, generator=gen),
  )

  t_action = action.clone().requires_grad_(True)
  next_aux, next_rep = dyn(rep_state, t_action, aux, sim_ctx)
  ((next_aux * w_aux).sum() + (next_rep * w_rep).sum()).backward()

  mrep = GenCoordRepresentation(rep)
  params, buffers = module_state(dyn)
  args = [to_mx(t) for t in (rep_state, action, aux, sim_ctx)]
  got_aux, got_rep = mm.dynamics_forward(params, buffers, mrep, *args)
  assert_close(got_aux, next_aux)
  assert_close(got_rep, next_rep)

  def loss(p, a):
    na, nr = mm.dynamics_forward(p, buffers, mrep, args[0], a, args[2], args[3])
    return (na * to_mx(w_aux)).sum() + (nr * to_mx(w_rep)).sum()

  g_params, g_action = mx.grad(loss, argnums=[0, 1])(params, args[1])
  assert_tree_close(g_params, _torch_grads(dyn))
  assert_close(g_action, t_action.grad)


GOAL_DIMS = {"motion": 37, "velocity": 3}


def _actor(slot_mix: dict[str, float], history_length: int = 2):
  torch.manual_seed(4)
  specs = [
    TaskSpec(name=n, goal_dim=d, extract_training_goal=lambda *a: None)
    for n, d in GOAL_DIMS.items()
  ]
  actor = MultiEncoderAE(
    obs_dim=11,
    action_dim=6,
    task_specs=specs,
    slot_mix=slot_mix,
    latent_dim=8,
    hidden_dims=(32, 24, 16),
    latent_bc_weight=0.1,
    history_length=history_length,
  )
  _warm_normalizers(actor, torch.Generator().manual_seed(5))
  return actor


def _obs(batch: int, history_length: int = 2) -> dict[str, torch.Tensor]:
  gen = torch.Generator().manual_seed(6)
  obs = {"history": torch.randn(batch, history_length, 11, generator=gen)}
  for name, dim in GOAL_DIMS.items():
    obs[f"goal_{name}"] = torch.randn(batch, dim, generator=gen)
  return obs


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(
  "slot_mix",
  [{"motion": 1.0, "velocity": 0.0}, {"motion": 0.75, "velocity": 0.25}],
  ids=["motion-only", "mixed"],
)
def test_actor_forward_aux_loss_and_gradients(device, slot_mix, training):
  actor = _actor(slot_mix)
  actor.train(training)
  obs = _obs(100)
  td = TensorDict(obs, batch_size=[100])
  w = torch.randn(100, 6, generator=torch.Generator().manual_seed(7))
  actions = actor(td)
  aux = actor.auxiliary_loss()
  ((actions * w).sum() + aux.sum() * 3.0).backward()

  m_actor = mm.MultiEncoderAE(actor)
  params, buffers = module_state(actor)
  m_obs = {k: to_mx(v) for k, v in obs.items()}
  got_actions, got_aux = m_actor(params, buffers, m_obs, training)
  assert_close(got_actions, actions)
  assert_close(got_aux, aux)

  def loss(p):
    a, x = m_actor(p, buffers, m_obs, training)
    return (a * to_mx(w)).sum() + x.sum() * 3.0

  grads = mx.grad(loss)(params)
  torch_grads = _torch_grads(actor)
  # torch leaves an unused encoder's grad None; MLX returns zeros there.
  active = set(m_actor.active_param_keys(params, 100))
  assert set(torch_grads) == active
  assert_tree_close({k: grads[k] for k in active}, torch_grads)
  for k in set(params) - active:
    assert not mx.any(grads[k]).item()


def test_actor_update_normalization(device):
  actor = _actor({"motion": 0.75, "velocity": 0.25})
  obs = _obs(64)
  m_actor = mm.MultiEncoderAE(actor)
  _, buffers = module_state(actor)
  actor.train()
  actor.update_normalization(TensorDict(obs, batch_size=[64]))
  got = m_actor.update_normalization(buffers, {k: to_mx(v) for k, v in obs.items()})
  assert_tree_close(got, dict(actor.named_buffers()))


def test_actor_muon_keys_match_build_optimizers():
  actor = _actor({"motion": 1.0, "velocity": 0.0})
  _, muon = build_optimizers([actor], 1e-3)
  ids = {id(p) for p in muon.param_groups[0]["params"]}
  want = {k for k, p in actor.named_parameters() if id(p) in ids}
  params, _ = module_state(actor)
  assert set(mm.MultiEncoderAE(actor).muon_keys(params)) == want


def test_load_module_state_round_trip():
  actor = _actor({"motion": 1.0, "velocity": 0.0})
  params, buffers = module_state(actor)
  params = {k: v * 2 for k, v in params.items()}
  load_module_state(actor, params, buffers)
  for k, p in actor.named_parameters():
    assert torch.equal(p, to_torch(params[k]))
