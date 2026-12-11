"""MLX optimizers and gradient clipping against the torch ones the learners use."""

from __future__ import annotations

import mlx.core as mx
import pytest
import torch

from supermimic.learners.learner_utils import build_optimizers, newton_schulz
from supermimic.mlx import models as mm
from supermimic.mlx import optim as mo
from supermimic.mlx.bridge import module_state, to_mx
from supermimic.models import build_mlp
from tests.mlx.helpers import assert_close, assert_tree_close, rel_err

LR = 2e-4
COEFFS, STEPS, EPS = mo.MUON_NS_COEFFICIENTS, mo.MUON_NS_STEPS, mo.MUON_EPS


def test_muon_constants_are_torchs_defaults():
  muon = build_optimizers([build_mlp(4, (8, 8), 2)], LR, muon_ns_fp32=True)[1]
  group = muon.param_groups[0]
  assert group["momentum"] == mo.MUON_MOMENTUM
  assert group["weight_decay"] == mo.MUON_WEIGHT_DECAY
  assert tuple(group["ns_coefficients"]) == COEFFS
  assert (group["ns_steps"], group["eps"], group["nesterov"]) == (STEPS, EPS, True)


@pytest.mark.parametrize("shape", [(64, 64), (128, 48), (48, 128)])
def test_newton_schulz(device, shape):
  g = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
  assert_close(
    mo.newton_schulz(to_mx(g)), newton_schulz(g, COEFFS, STEPS, EPS, torch.float32)
  )


@pytest.mark.parametrize("weight", [0.05, 0.1, 0.5, 0.95])
def test_lerp(device, weight):
  gen = torch.Generator().manual_seed(1)
  a, b = torch.randn(50, generator=gen), torch.randn(50, generator=gen)
  assert_close(mo.lerp(to_mx(a), to_mx(b), weight), torch.lerp(a, b, weight))


@pytest.mark.parametrize("scale", [1e-3, 1.0, 50.0])
def test_clip_by_norm_then_by_value(device, scale):
  gen = torch.Generator().manual_seed(2)
  grads = {f"g{i}": torch.randn(30, i + 1, generator=gen) * scale for i in range(3)}
  params = [torch.nn.Parameter(torch.zeros_like(g)) for g in grads.values()]
  for p, g in zip(params, grads.values(), strict=True):
    p.grad = g.clone()
  norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
  torch.nn.utils.clip_grad_value_(params, 0.1)

  got, got_norm = mo.clip_grad_norm({k: to_mx(g) for k, g in grads.items()}, 1.0)
  got = mo.clip_grad_value(got, 0.1)
  assert_close(got_norm, norm)
  for k, p in zip(grads, params, strict=True):
    assert_close(got[k], p.grad, what=k)


@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.9, 0.95)], ids=["wm", "actor"])
def test_optimizer_steps(device, betas):
  """Five Adam + fp32-NS Muon steps on identical gradients. The parameters barely
  move in five steps, so the total update is what has to agree."""
  torch.manual_seed(3)
  net = build_mlp(10, (64, 48, 64), 5)
  params, _ = module_state(net)
  start = {k: p.detach().clone() for k, p in net.named_parameters()}
  optimizers = build_optimizers([net], LR, betas=betas, muon_ns_fp32=True)
  muon_keys = mm.mlp_hidden_weight_keys(params, "")
  opt = mo.Optimizers(params, params, muon_keys, LR, betas)
  assert muon_keys == ["3.weight", "6.weight"]

  gen = torch.Generator().manual_seed(4)
  state = opt.state
  for i in range(5):
    grads = {
      k: torch.randn(p.shape, generator=gen) * 10.0 ** (-i) for k, p in start.items()
    }
    for k, p in net.named_parameters():
      p.grad = grads[k].clone()
    for o in optimizers:
      o.step()
    m_grads = {k: to_mx(g) for k, g in grads.items()}
    params, state = opt.apply(params, m_grads, state, opt.next_scalars())

  want = {k: p.detach() for k, p in net.named_parameters()}
  assert_tree_close(params, want)
  # Update = parameter change; subtracting loses digits: |p| / |update| ~ 1e2-1e3
  # times float32's 6e-8, so 1e-4 is float32's own floor here, not slack.
  for k in want:
    got_update = params[k] - to_mx(start[k])
    assert rel_err(got_update, want[k] - start[k]) < 1e-4, k


def test_keys_left_out_are_untouched(device):
  """torch skips parameters whose grad is None, Muon's weight decay included."""
  torch.manual_seed(5)
  params, _ = module_state(build_mlp(4, (8, 8), 2))
  active = [k for k in params if k != "3.weight"]
  opt = mo.Optimizers(params, active, ["3.weight"], LR)
  grads = {k: mx.ones_like(v) for k, v in params.items()}
  new, _ = opt.apply(params, grads, opt.state, opt.next_scalars())
  assert mx.array_equal(new["3.weight"], params["3.weight"])
  assert not mx.array_equal(new["0.weight"], params["0.weight"])


def test_resuming_continues_the_same_updates(device, tmp_path):
  """Saved and reloaded through a file, the optimizer state gives the updates it
  would have given anyway."""
  torch.manual_seed(6)
  net = build_mlp(6, (8, 8), 3)
  start, _ = module_state(net)

  def make():
    return mo.Optimizers(start, start, ["3.weight"], LR)

  def train(opt, params, steps):
    for i in steps:
      grads = {
        k: mx.random.normal(v.shape, key=mx.random.key(i)) for k, v in start.items()
      }
      params, opt.state = opt.apply(params, grads, opt.state, opt.next_scalars())
    return params

  run, resumed = make(), make()
  params = train(run, start, range(3))
  torch.save(run.state_dict(), tmp_path / "state.pt")
  resumed.load_state_dict(torch.load(tmp_path / "state.pt"))
  got, want = (train(opt, params, range(3, 6)) for opt in (resumed, run))
  fresh = train(make(), params, range(3, 6))
  for k in want:
    assert mx.array_equal(got[k], want[k]), k
    assert not mx.array_equal(fresh[k], want[k]), k

  other = mo.Optimizers(start, start, [], LR)
  with pytest.raises(ValueError, match="other parameters"):
    other.load_state_dict(run.state_dict())
