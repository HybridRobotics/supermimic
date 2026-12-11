"""Forward kinematics on ``mlx.core``.

Added by Hongyi Hao, 2026. Follows mjlab's ``ForwardKinematics.__call__`` step
by step on the constants (``consts``, ``col``) of a built torch instance, so it
returns the same world-frame bodies and stays differentiable.

mjlab runs the pass on per-component tensors to help torch's compiler fuse it.
Here that form makes ``mx.compile`` fuse more arrays into one kernel than Metal
has buffers for, so vectors and quaternions stay whole.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx

from supermimic.mlx.bridge import to_mx
from supermimic.mlx.math import cross, quat_apply

if TYPE_CHECKING:
  from mjlab.utils.forward_kinematics import ForwardKinematics as TorchFK


class ForwardKinematics:
  def __init__(self, fk: TorchFK):
    # Per path step, for the R returned bodies: the joint column, the hinge anchor
    # and axis in the parent frame, the negated anchor in the step frame, the offset
    # quaternion o, o * (0, axis), and qpos0.
    consts = to_mx(fk.consts)  # (depth, R, 18)
    cols = to_mx(fk.col, mx.int32)  # (depth, R)
    self.steps = [
      (cols[d], *mx.split(consts[d], [3, 6, 9, 13, 17], axis=-1))
      for d in range(consts.shape[0])
    ]
    self.joint_names = list(fk.joint_names)
    mx.eval(self.steps)  # constants of every compiled rollout

  def __call__(
    self,
    root_pos: mx.array,
    root_quat: mx.array,
    joint_pos: mx.array,
    root_lin_vel: mx.array,
    root_ang_vel: mx.array,
    joint_vel: mx.array,
  ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Positions ``(..., R, 3)``, quaternions ``(..., R, 4)``, linear and angular
    velocities ``(..., R, 3)`` of the bodies, in the world frame."""
    # Steps without a hinge read the zero pad after the J joints.
    pad = [(0, 0)] * (joint_pos.ndim - 1) + [(0, 1)]
    joint_pos, joint_vel = mx.pad(joint_pos, pad), mx.pad(joint_vel, pad)
    shape = (*joint_pos.shape[:-1], self.steps[0][0].shape[0])
    pos = lin = ang = mx.zeros((*shape, 3))
    quat = mx.broadcast_to(mx.array([1.0, 0.0, 0.0, 0.0]), (*shape, 4))
    for (
      col,
      parent_anchor,
      parent_axis,
      neg_anchor,
      offset,
      turned,
      qpos0,
    ) in self.steps:
      half = (mx.take(joint_pos, col, axis=-1)[..., None] - qpos0) / 2
      # The hinge anchor and twist in the root frame, from the parent's pose.
      anchor = pos + _rotate(quat, parent_anchor)
      rate = mx.take(joint_vel, col, axis=-1)[..., None]
      twist = _rotate(quat, parent_axis) * rate
      quat = _mul(quat, mx.cos(half) * offset + mx.sin(half) * turned)
      pos = anchor + _rotate(quat, neg_anchor)
      ang = ang + twist
      lin = lin + cross(anchor, twist)

    root = root_quat / mx.sqrt(mx.square(root_quat).sum(-1, keepdims=True))
    root = mx.broadcast_to(root[..., None, :], (*shape, 4))
    pos = quat_apply(root, pos)
    ang = root_ang_vel[..., None, :] + quat_apply(root, ang)
    lin = root_lin_vel[..., None, :] + quat_apply(root, lin)
    lin = lin + cross(ang, pos)
    pos = root_pos[..., None, :] + pos
    return pos, _mul(root, quat), lin, ang


def _rotate(q: mx.array, v: mx.array) -> mx.array:
  """Constant vectors ``v`` (R, 3), turned by unit quaternions ``q`` (..., R, 4)."""
  return quat_apply(q, mx.broadcast_to(v, (*q.shape[:-1], 3)))


def _mul(a: mx.array, b: mx.array) -> mx.array:
  """The Hamilton product, in mjlab's forward-kinematics form."""
  aw, ax, ay, az = (a[..., i] for i in range(4))
  bw, bx, by, bz = (b[..., i] for i in range(4))
  return mx.stack(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ],
    axis=-1,
  )
