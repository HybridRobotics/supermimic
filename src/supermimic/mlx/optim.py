"""Functional optimizers matching ``supermimic.learners.learner_utils``.

Added by Hongyi Hao, 2026. ``build_optimizers`` in torch puts Muon on the hidden
Linear weights of every MLP and Adam on everything else, both at one learning
rate. MLX ships both optimizers, but neither matches torch's update:

- ``mlx.optimizers.Adam`` skips bias correction unless asked, and folds it in a
  different order. :func:`adam_update` follows torch's fused Adam kernel.
- ``mlx.optimizers.Muon`` adds L2 weight decay to the gradient (torch decays the
  weights, decoupled) and scales the step by ``sqrt(max(1, rows/cols))`` (torch's
  ``match_rms_adamw`` uses ``0.2 * sqrt(max(rows, cols))``). :func:`muon_update`
  is torch's ``_single_tensor_muon`` with Newton-Schulz in float32, the same as
  ``Fp32NsMuon``, the approved parity reference (torch runs it in bfloat16).

The step count and anything derived from it are passed in as arrays, so a
compiled training step does not retrace each step.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import mlx.core as mx
import numpy as np

from supermimic.mlx.bridge import Params, to_mx, to_torch

OptState = dict[str, Params]  # Adam moments "m" and "v", Muon momentum "muon"

# torch.optim.Muon defaults (torch/optim/_muon.py).
MUON_MOMENTUM = 0.95
MUON_WEIGHT_DECAY = 0.1
MUON_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
MUON_NS_STEPS = 5
MUON_EPS = 1e-7


def _f32(x: float) -> float:
  return float(np.float32(x))


def lerp(start: mx.array, end: mx.array, weight: float) -> mx.array:
  """``torch.lerp`` with a scalar weight, branch for branch."""
  w = np.float32(weight)
  if abs(w) < 0.5:
    return start + _f32(w) * (end - start)
  return end - (end - start) * _f32(np.float32(1.0) - w)


def newton_schulz(grad: mx.array) -> mx.array:
  """torch's ``_zeropower_via_newtonschulz`` in float32."""
  a, b, c = MUON_NS_COEFFICIENTS
  ortho = grad.astype(mx.float32)
  transpose = grad.shape[0] > grad.shape[1]
  if transpose:
    ortho = ortho.T
  ortho = ortho / mx.maximum(mx.linalg.norm(ortho), MUON_EPS)
  for _ in range(MUON_NS_STEPS):
    gram = ortho @ ortho.T
    gram_update = mx.addmm(gram, gram, gram, alpha=c, beta=b)
    ortho = mx.addmm(ortho, gram_update, ortho, alpha=1.0, beta=a)
  return ortho.T if transpose else ortho


def muon_update(
  param: mx.array, grad: mx.array, buf: mx.array, lr: float
) -> tuple[mx.array, mx.array]:
  """One Muon step (Nesterov, decoupled weight decay, ``match_rms_adamw``)."""
  buf = lerp(buf, grad, 1 - MUON_MOMENTUM)
  update = lerp(grad, buf, MUON_MOMENTUM)
  update = newton_schulz(update)
  adjusted_lr = lr * (0.2 * math.sqrt(max(param.shape[0], param.shape[1])))
  param = param * _f32(1 - lr * MUON_WEIGHT_DECAY)
  param = param + update * _f32(-adjusted_lr)
  return param, buf


def adam_update(
  param: mx.array,
  grad: mx.array,
  m: mx.array,
  v: mx.array,
  betas: tuple[float, float],
  step_size: mx.array,
  bias_correction2_sqrt: mx.array,
  eps: float = 1e-8,
) -> tuple[mx.array, mx.array, mx.array]:
  """torch's fused Adam: ``m.lerp_(g, 1 - b1)``, ``v = v * b2 + (1 - b2) g^2``,
  ``p -= step_size * m / (sqrt(v) / sqrt(bc2) + eps)``."""
  beta1, beta2 = betas
  m = lerp(m, grad, 1 - beta1)
  v = v * _f32(beta2) + _f32(1 - beta2) * grad * grad
  denom = mx.sqrt(v) / bias_correction2_sqrt + eps
  return param - step_size * m / denom, m, v


def clip_grad_norm(grads: Params, max_norm: float) -> tuple[Params, mx.array]:
  """``torch.nn.utils.clip_grad_norm_``: norm of per-tensor norms; scale by
  ``min(max_norm / (norm + 1e-6), 1)``."""
  norms = [mx.linalg.norm(g.reshape(-1)) for g in grads.values()]
  total = mx.linalg.norm(mx.stack(norms))
  coef = mx.minimum(max_norm / (total + 1e-6), 1.0)
  return {k: g * coef for k, g in grads.items()}, total


def clip_grad_value(grads: Params, clip_value: float) -> Params:
  return {k: mx.clip(g, -clip_value, clip_value) for k, g in grads.items()}


class Optimizers:
  """torch's ``build_optimizers`` pair over a parameter dict: Muon on
  ``muon_keys``, Adam on the other ``keys``. Keys outside ``keys`` are left as
  they are (torch skips parameters whose ``grad`` is None)."""

  def __init__(
    self,
    params: Params,
    keys: Iterable[str],
    muon_keys: Iterable[str],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
  ):
    keys = list(keys)
    muon = set(muon_keys)
    self.adam_keys = [k for k in keys if k not in muon]
    self.muon_keys = [k for k in keys if k in muon]
    self.lr = lr
    self.betas = betas
    self.step_count = 0
    self.state: OptState = {
      "m": {k: mx.zeros_like(params[k]) for k in self.adam_keys},
      "v": {k: mx.zeros_like(params[k]) for k in self.adam_keys},
      "muon": {k: mx.zeros_like(params[k]) for k in self.muon_keys},
    }

  def state_dict(self) -> dict[str, Any]:
    """The step count and moments, as torch tensors, to resume training from."""
    state = {
      name: {k: to_torch(x) for k, x in moments.items()}
      for name, moments in self.state.items()
    }
    return {"step_count": self.step_count, "state": state}

  def load_state_dict(self, saved: dict[str, Any]) -> None:
    for name, moments in self.state.items():
      if saved["state"][name].keys() != moments.keys():
        raise ValueError(f"the saved {name} state is for other parameters")
      self.state[name] = {k: to_mx(x) for k, x in saved["state"][name].items()}
    self.step_count = saved["step_count"]

  def next_scalars(self) -> dict[str, mx.array]:
    """Advance the step count; Adam's step-dependent scalars for this step,
    computed in double like torch's fused kernel and then narrowed."""
    self.step_count += 1
    beta1, beta2 = self.betas
    step = self.step_count
    lr = _f32(self.lr)  # torch keeps Adam's lr as a float32 tensor
    return {
      "step_size": mx.array(lr / (1 - beta1**step)),
      "bias_correction2_sqrt": mx.array(math.sqrt(1 - beta2**step)),
    }

  def apply(
    self,
    params: Params,
    grads: Params,
    state: OptState,
    scalars: dict[str, mx.array],
  ) -> tuple[Params, OptState]:
    """Pure update: ``(new_params, new_state)``; traceable by ``mx.compile``."""
    params = dict(params)
    m, v, muon = dict(state["m"]), dict(state["v"]), dict(state["muon"])
    for k in self.adam_keys:
      params[k], m[k], v[k] = adam_update(
        params[k],
        grads[k],
        m[k],
        v[k],
        self.betas,
        scalars["step_size"],
        scalars["bias_correction2_sqrt"],
      )
    for k in self.muon_keys:
      params[k], muon[k] = muon_update(params[k], grads[k], muon[k], self.lr)
    return params, {"m": m, "v": v, "muon": muon}
