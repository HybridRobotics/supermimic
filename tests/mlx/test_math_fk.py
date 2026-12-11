"""MLX quaternion helpers and forward kinematics against mjlab's torch versions."""

from __future__ import annotations

import mlx.core as mx
import pytest
import torch
from mjlab.utils.lab_api import math as tmath

from supermimic.mlx import math as mmath
from supermimic.mlx.bridge import to_mx
from supermimic.mlx.fk import ForwardKinematics
from supermimic.utils import helpers as thelp
from tests.mlx.helpers import (
  assert_as_accurate_as_torch,
  assert_close,
  g1_fk,
  random_full_state,
  random_quat,
)

N = 257


def _inputs():
  gen = torch.Generator().manual_seed(0)
  q1, q2 = random_quat(gen, N), random_quat(gen, N)
  # Edge cases: identity, a pure 180-degree turn, a negative-w quaternion and an
  # unnormalized one.
  q1[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  q1[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])
  q1[2] = -q1[2].abs()
  q1[3] = q1[3] * 3.0
  v = torch.randn(N, 3, generator=gen)
  return q1, q2, v


def _near(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """``q`` turned by the rotation vector ``v / 2`` (|v| is ~1.6 on average)."""
  identity = torch.zeros_like(q)
  identity[:, 0] = 1.0
  return tmath.quat_mul(q, thelp.quat_integrate(identity, v, 0.5))


CASES = {
  "quat_mul": (tmath.quat_mul, mmath.quat_mul, lambda q1, q2, v: (q1, q2)),
  "quat_inv": (tmath.quat_inv, mmath.quat_inv, lambda q1, q2, v: (q1,)),
  "quat_apply": (tmath.quat_apply, mmath.quat_apply, lambda q1, q2, v: (q1, v)),
  "quat_apply_inverse": (
    tmath.quat_apply_inverse,
    mmath.quat_apply_inverse,
    lambda q1, q2, v: (q1, v),
  ),
  "yaw_quat": (tmath.yaw_quat, mmath.yaw_quat, lambda q1, q2, v: (q1,)),
  "matrix_from_quat": (
    tmath.matrix_from_quat,
    mmath.matrix_from_quat,
    lambda q1, q2, v: (q1,),
  ),
  "quat_to_rot6d": (thelp.quat_to_rot6d, mmath.quat_to_rot6d, lambda q1, q2, v: (q1,)),
  "quat_integrate": (
    lambda q, w: thelp.quat_integrate(q, w, 0.02),
    lambda q, w: mmath.quat_integrate(q, w, 0.02),
    lambda q1, q2, v: (q1, v * 5),
  ),
  # Pairs at most ~115 degrees apart; acos near -1 is checked separately below.
  "rotation_error_magnitude": (
    thelp.rotation_error_magnitude,
    mmath.rotation_error_magnitude,
    lambda q1, q2, v: (
      tmath.matrix_from_quat(q1),
      tmath.matrix_from_quat(_near(q1, v)),
    ),
  ),
  "small_matmul": (
    thelp.small_matmul,
    mmath.small_matmul,
    lambda q1, q2, v: (tmath.matrix_from_quat(q1), v[..., None]),
  ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_math_values_and_gradients(device, name):
  torch_fn, mlx_fn, pick = CASES[name]
  args = [a.clone() for a in pick(*_inputs())]
  if name == "rotation_error_magnitude":
    args[1][0] = args[0][0]  # identical rotations: the clamped acos edge
  weights = torch.randn(
    torch_fn(*args).shape, generator=torch.Generator().manual_seed(1)
  )

  targs = [a.clone().requires_grad_(True) for a in args]
  (torch_fn(*targs) * weights).sum().backward()

  margs = [to_mx(a) for a in args]
  assert_close(mlx_fn(*margs), torch_fn(*args), what=name)

  def loss(*xs):
    return (mlx_fn(*xs) * to_mx(weights)).sum()

  grads = mx.grad(loss, argnums=list(range(len(margs))))(*margs)
  grads = grads if isinstance(grads, tuple) else (grads,)
  for g, t in zip(grads, targs, strict=True):
    assert_close(g, t.grad, what=f"d{name}")


def test_subtract_frame_transforms(device):
  q1, q2, v = _inputs()
  p2 = torch.randn(N, 3, generator=torch.Generator().manual_seed(2))
  want = tmath.subtract_frame_transforms(v, q1, p2, q2)
  got = mmath.subtract_frame_transforms(to_mx(v), to_mx(q1), to_mx(p2), to_mx(q2))
  for g, w in zip(got, want, strict=True):
    assert_close(g, w)


def test_forward_kinematics_values_and_gradients(device):
  fk = g1_fk()
  states = random_full_state(torch.Generator().manual_seed(4), 64)
  n = 29
  parts = [
    states[:, :3],
    states[:, 3:7],
    states[:, 7 : 7 + n],
    states[:, 7 + n : 10 + n],
    states[:, 10 + n : 13 + n],
    states[:, 13 + n :],
  ]
  tparts = [p.clone().requires_grad_(True) for p in parts]
  want = fk(*tparts)
  gen = torch.Generator().manual_seed(5)
  weights = [torch.randn(w.shape, generator=gen) for w in want]
  sum((w * c).sum() for w, c in zip(want, weights, strict=True)).backward()

  mfk = ForwardKinematics(fk)
  mparts = [to_mx(p) for p in parts]
  got = mfk(*mparts)
  for g, w in zip(got, want, strict=True):
    assert_close(g, w)

  def loss(*xs):
    out = mfk(*xs)
    return sum((o * to_mx(c)).sum() for o, c in zip(out, weights, strict=True))

  grads = mx.grad(loss, argnums=list(range(6)))(*mparts)
  for g, t in zip(grads, tparts, strict=True):
    assert_close(g, t.grad)


def test_rotation_error_near_180_degrees_is_as_accurate_as_torch(device):
  """acos'(x) = -1/sqrt(1 - x^2) blows up as two rotations near 180 degrees, so
  one ulp in the trace moves the gradient by ~1e-2 relative in torch's own
  float32 too (measured: torch 7.8e-3, MLX 9.2e-3 from float64). The bound there
  is torch's own float32 accuracy, not 1e-5."""
  gen = torch.Generator().manual_seed(9)
  q1 = random_quat(gen, 64)
  flip = random_quat(gen, 64) * 0.004
  flip[:, 1:] += torch.randn(64, 3, generator=gen)  # ~180 degrees, +-0.5
  q2 = tmath.quat_mul(q1, flip / flip.norm(dim=-1, keepdim=True))
  a, b = tmath.matrix_from_quat(q1), tmath.matrix_from_quat(q2)
  w = torch.randn(64, generator=gen)

  def torch_grad(dtype):
    ta, tb = (x.to(dtype).clone().requires_grad_(True) for x in (a, b))
    (thelp.rotation_error_magnitude(ta, tb) * w.to(dtype)).sum().backward()
    return ta.grad

  def loss(x, y):
    return (mmath.rotation_error_magnitude(x, y) * to_mx(w)).sum()

  got = mx.grad(loss)(to_mx(a), to_mx(b))
  assert_as_accurate_as_torch(got, torch_grad(torch.float32), torch_grad(torch.float64))
