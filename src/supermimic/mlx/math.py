"""Quaternion and rotation helpers on ``mlx.core``.

Added by Hongyi Hao, 2026. Each function mirrors, op for op, the torch function
of the same name in ``mjlab.utils.lab_api.math`` or ``supermimic.utils.helpers``
(quaternions are ``(w, x, y, z)``), so the two backends round alike.
"""

from __future__ import annotations

import mlx.core as mx


def cross(a: mx.array, b: mx.array) -> mx.array:
  return mx.linalg.cross(a, b, axis=-1)


def normalize(x: mx.array, eps: float = 1e-9) -> mx.array:
  return x / mx.maximum(mx.linalg.norm(x, axis=-1), eps)[..., None]


def quat_conjugate(q: mx.array) -> mx.array:
  return mx.concatenate([q[..., 0:1], -q[..., 1:]], axis=-1)


def quat_inv(q: mx.array, eps: float = 1e-9) -> mx.array:
  return quat_conjugate(q) / mx.maximum((q * q).sum(-1, keepdims=True), eps)


def quat_mul(q1: mx.array, q2: mx.array) -> mx.array:
  """mjlab's 8-multiply Hamilton product."""
  w1, x1, y1, z1 = (q1[..., i] for i in range(4))
  w2, x2, y2, z2 = (q2[..., i] for i in range(4))
  ww = (z1 + x1) * (x2 + y2)
  yy = (w1 - y1) * (w2 + z2)
  zz = (w1 + y1) * (w2 - z2)
  xx = ww + yy + zz
  qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
  w = qq - ww + (z1 - y1) * (y2 - z2)
  x = qq - xx + (x1 + w1) * (x2 + w2)
  y = qq - yy + (w1 - x1) * (y2 + z2)
  z = qq - zz + (z1 + y1) * (w2 - x2)
  return mx.stack([w, x, y, z], axis=-1)


def quat_apply(quat: mx.array, vec: mx.array) -> mx.array:
  xyz = quat[..., 1:]
  t = cross(xyz, vec) * 2
  return vec + quat[..., 0:1] * t + cross(xyz, t)


def quat_apply_inverse(quat: mx.array, vec: mx.array) -> mx.array:
  xyz = quat[..., 1:]
  t = cross(xyz, vec) * 2
  return vec - quat[..., 0:1] * t + cross(xyz, t)


def yaw_quat(quat: mx.array) -> mx.array:
  qw, qx, qy, qz = (quat[..., i] for i in range(4))
  yaw = mx.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
  zero = mx.zeros_like(yaw)
  return normalize(mx.stack([mx.cos(yaw / 2), zero, zero, mx.sin(yaw / 2)], -1))


def matrix_from_quat(quaternions: mx.array) -> mx.array:
  r, i, j, k = (quaternions[..., n] for n in range(4))
  two_s = 2.0 / (quaternions * quaternions).sum(-1)
  o = mx.stack(
    [
      1 - two_s * (j * j + k * k),
      two_s * (i * j - k * r),
      two_s * (i * k + j * r),
      two_s * (i * j + k * r),
      1 - two_s * (i * i + k * k),
      two_s * (j * k - i * r),
      two_s * (i * k - j * r),
      two_s * (j * k + i * r),
      1 - two_s * (i * i + j * j),
    ],
    axis=-1,
  )
  return o.reshape(*quaternions.shape[:-1], 3, 3)


def subtract_frame_transforms(
  t01: mx.array, q01: mx.array, t02: mx.array, q02: mx.array
) -> tuple[mx.array, mx.array]:
  q10 = quat_inv(q01)
  return quat_apply(q10, t02 - t01), quat_mul(q10, q02)


def quat_to_rot6d(quat: mx.array) -> mx.array:
  """First two columns of the rotation matrix, row-major ``(..., 6)``."""
  mat = matrix_from_quat(quat)
  return mat[..., :2].reshape(*mat.shape[:-2], 6)


def quat_integrate(quat: mx.array, ang_vel: mx.array, dt: float) -> mx.array:
  omega = ang_vel * dt
  norm_sq = (omega * omega).sum(-1, keepdims=True)
  norm_safe = mx.sqrt(norm_sq + 1e-8)
  half_angle = norm_safe / 2
  axis = omega / norm_safe
  delta_q = mx.concatenate([mx.cos(half_angle), mx.sin(half_angle) * axis], axis=-1)
  q_next = quat_mul(delta_q, quat)
  return q_next / mx.linalg.norm(q_next, axis=-1, keepdims=True)


def small_matmul(a: mx.array, b: mx.array) -> mx.array:
  """``a @ b`` as a broadcast multiply and sum, like the torch helper."""
  return (a[..., None] * mx.expand_dims(b, -3)).sum(-2)


def rotation_error_magnitude(mat1: mx.array, mat2: mx.array) -> mx.array:
  tr = (mat1 * mat2).sum(axis=(-2, -1))
  cos_angle = mx.clip((tr - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)
  return mx.arccos(cos_angle)
