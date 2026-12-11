"""Functional MLX versions of ``supermimic.models``.

Added by Hongyi Hao, 2026. Each model is a small object holding its static
config; its forward is a function of ``(params, buffers, ...)``, the flat dicts
from :func:`supermimic.mlx.bridge.module_state`. Semantics follow the torch
modules: ``Linear -> LayerNorm(eps 1e-5) -> GELU(exact)`` blocks, rsl_rl's
``EmpiricalNormalization`` (``(x - mean) / (std + 1e-2)``, no clipping), a tanh
latent per task encoder, and the latent-BC auxiliary loss.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mlx.core as mx

from supermimic.mlx.bridge import Params

if TYPE_CHECKING:
  from supermimic.mlx.representation import GenCoordRepresentation
  from supermimic.models import MultiEncoderAE as TorchMultiEncoderAE

NORMALIZER_EPS = 1e-2  # rsl_rl EmpiricalNormalization default
LAYER_NORM_EPS = 1e-5  # torch.nn.LayerNorm default
_SQRT1_2 = 1.0 / math.sqrt(2.0)


def _key(prefix: str, name: str) -> str:
  return f"{prefix}.{name}" if prefix else name


def linear(params: Params, prefix: str, x: mx.array) -> mx.array:
  w, b = params[_key(prefix, "weight")], params[_key(prefix, "bias")]
  flat = x.reshape(-1, x.shape[-1])
  return mx.addmm(b, flat, w.T).reshape(*x.shape[:-1], w.shape[0])


def gelu(x: mx.array) -> mx.array:
  """Exact (erf) GELU, as torch's ``nn.GELU()`` computes it."""
  return x * 0.5 * (1.0 + mx.erf(x * _SQRT1_2))


def mlp_linear_count(params: Params, prefix: str) -> int:
  """Linear layers in a ``build_mlp`` Sequential: entries 0, 3, 6, ..."""
  n = 0
  while _key(prefix, f"{3 * n}.weight") in params:
    n += 1
  return n


def mlp(params: Params, prefix: str, x: mx.array) -> mx.array:
  """``build_mlp``: ``(Linear -> LayerNorm -> GELU)* -> Linear``."""
  n = mlp_linear_count(params, prefix)
  for i in range(n - 1):
    x = linear(params, _key(prefix, str(3 * i)), x)
    ln = _key(prefix, str(3 * i + 1))
    x = mx.fast.layer_norm(
      x, params[f"{ln}.weight"], params[f"{ln}.bias"], LAYER_NORM_EPS
    )
    x = gelu(x)
  return linear(params, _key(prefix, str(3 * (n - 1))), x)


def mlp_hidden_weight_keys(params: Params, prefix: str) -> list[str]:
  """The Linear weights between the first and the last (Muon's share)."""
  n = mlp_linear_count(params, prefix)
  return [_key(prefix, f"{3 * i}.weight") for i in range(1, n - 1)]


# ---------------------------------------------------------------------------
# EmpiricalNormalization
# ---------------------------------------------------------------------------


def normalize(buffers: Params, prefix: str, x: mx.array) -> mx.array:
  return (x - buffers[f"{prefix}._mean"]) / (buffers[f"{prefix}._std"] + NORMALIZER_EPS)


def normalizer_update(buffers: Params, prefix: str, x: mx.array) -> Params:
  """rsl_rl's ``EmpiricalNormalization.update`` (train mode, no ``until``) on a
  ``(N, D)`` batch; returns the four new buffers."""
  mean, var = buffers[f"{prefix}._mean"], buffers[f"{prefix}._var"]
  count = buffers[f"{prefix}.count"]
  count_x = mx.array(x.shape[0], dtype=count.dtype)
  mean_x = mx.mean(x, axis=0, keepdims=True)
  var_x = mx.mean(mx.square(x - mean_x), axis=0, keepdims=True)  # biased
  count = count + count_x
  rate = count_x / count  # int64 / int64 -> float32, as in torch
  delta_mean = mean_x - mean
  mean = mean + rate * delta_mean
  var = var + rate * (var_x - var + delta_mean * (mean_x - mean))
  return {
    f"{prefix}._mean": mean,
    f"{prefix}._var": var,
    f"{prefix}._std": mx.sqrt(var),
    f"{prefix}.count": count,
  }


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------


def dynamics_proc(buffers: Params, action: mx.array) -> mx.array:
  return action * buffers["action_scale"] + buffers["action_offset"]


def dynamics_forward(
  params: Params,
  buffers: Params,
  representation: GenCoordRepresentation,
  rep_state: mx.array,
  action: mx.array,
  aux_state: mx.array,
  sim_ctx: mx.array,
) -> tuple[mx.array, mx.array]:
  """``Dynamics.forward``: ``(next_aux, next_rep)``."""
  state_norm = normalize(buffers, "state_normalizer", rep_state)
  action_norm = normalize(buffers, "action_normalizer", dynamics_proc(buffers, action))
  x = mx.concatenate([state_norm, action_norm, sim_ctx], axis=-1)
  prediction = mlp(params, "mlp", x)
  return representation.apply_prediction(
    aux_state, rep_state, prediction, representation.dt
  )


# ---------------------------------------------------------------------------
# MultiEncoderAE
# ---------------------------------------------------------------------------


class MultiEncoderAE:
  """Static config of a torch ``MultiEncoderAE``; obs are plain dicts with
  ``history`` (B, H, D) and one ``goal_<task>`` per task."""

  def __init__(self, actor: TorchMultiEncoderAE):
    self._torch = actor  # its slot arithmetic is plain Python
    self.task_names = list(actor._task_names)
    self.anchor = actor._anchor
    self.latent_bc_weight = float(actor.latent_bc_weight)
    self.history_length = actor.history_length
    self.obs_dim = actor.obs_dim

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    return self._torch.slot_ranges(batch_size)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    self._torch.set_slot_mix(slot_mix)

  def active_param_keys(self, params: Params, batch_size: int) -> list[str]:
    """Parameters that get a gradient at ``batch_size``: torch leaves ``grad``
    None on an empty slot's encoder, so its optimizers skip it."""
    empty = {
      name
      for name, (lo, hi) in zip(
        self.task_names, self.slot_ranges(batch_size), strict=True
      )
      if lo == hi
    }
    return [k for k in params if not any(k.startswith(f"encoders.{n}.") for n in empty)]

  def __call__(
    self,
    params: Params,
    buffers: Params,
    obs: dict[str, mx.array],
    training: bool,
  ) -> tuple[mx.array, mx.array]:
    """``(actions, aux_loss)``; ``aux_loss`` is ``(B,)`` (zeros in eval mode)."""
    batch = obs["history"].shape[0]
    slots = self.slot_ranges(batch)
    latents = []
    for name, (lo, hi) in zip(self.task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = normalize(
        buffers, f"goal_normalizers.{name}", obs[f"goal_{name}"][lo:hi]
      )
      latents.append(mx.tanh(mlp(params, f"encoders.{name}", goal_n)))
    aux_loss = self._aux_loss(params, buffers, obs, slots, training)
    z = mx.concatenate(latents, axis=0)
    history_n = normalize(buffers, "obs_normalizer", obs["history"])
    x = mx.concatenate([z, history_n.reshape(batch, -1)], axis=-1)
    return mlp(params, "decoder", x), aux_loss

  def _aux_loss(
    self,
    params: Params,
    buffers: Params,
    obs: dict[str, mx.array],
    slots: list[tuple[int, int]],
    training: bool,
  ) -> mx.array:
    batch = obs["history"].shape[0]
    if not training or self.latent_bc_weight == 0.0:
      return mx.zeros((batch,))
    anchor = self.anchor
    anchor_goal_d = mx.stop_gradient(
      normalize(buffers, f"goal_normalizers.{anchor}", obs[f"goal_{anchor}"])
    )
    pieces = []
    for name, (lo, hi) in zip(self.task_names, slots, strict=True):
      if name == anchor or lo == hi:
        pieces.append(mx.zeros((hi - lo,)))
        continue
      goal_n_d = mx.stop_gradient(
        normalize(buffers, f"goal_normalizers.{name}", obs[f"goal_{name}"][lo:hi])
      )
      z = mx.tanh(mlp(params, f"encoders.{name}", goal_n_d))
      z_anchor = mx.stop_gradient(
        mx.tanh(mlp(params, f"encoders.{anchor}", anchor_goal_d[lo:hi]))
      )
      pieces.append(self.latent_bc_weight * mx.square(z - z_anchor).mean(-1))
    return mx.concatenate(pieces, axis=0)

  def update_normalization(self, buffers: Params, obs: dict[str, mx.array]) -> Params:
    """``MultiEncoderAE.update_normalization`` (train mode); returns new buffers."""
    current = obs["history"][:, -1]
    out = dict(buffers)
    out.update(normalizer_update(buffers, "obs_normalizer", current))
    for name, (lo, hi) in zip(
      self.task_names, self.slot_ranges(current.shape[0]), strict=True
    ):
      if lo == hi:
        continue
      prefix = f"goal_normalizers.{name}"
      out.update(normalizer_update(buffers, prefix, obs[f"goal_{name}"][lo:hi]))
    return out

  def muon_keys(self, params: Params) -> list[str]:
    prefixes = [f"encoders.{name}" for name in self.task_names] + ["decoder"]
    return [k for p in prefixes for k in mlp_hidden_weight_keys(params, p)]
