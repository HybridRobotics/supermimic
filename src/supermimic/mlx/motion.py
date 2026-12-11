"""The reference motion as MLX lookup tables.

Added by Hongyi Hao, 2026. Built once from mjlab's torch ``MotionLoader``. The
tracked bodies' reference states are precomputed for every frame with the
loader's own forward kinematics, so a lookup returns exactly what
``motion.body_state(frames)`` returns. The clip-boundary searches of the torch
code (``searchsorted`` over ``motion_ends``) become per-frame tables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx
import torch

from supermimic.mlx.bridge import to_mx

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader


class Motion:
  def __init__(self, motion: MotionLoader, chunk: int = 4096):
    self.joint_pos = to_mx(motion.joint_pos)
    self.joint_vel = to_mx(motion.joint_vel)
    self.root_pos_w = to_mx(motion.root_pos_w)
    self.root_quat_w = to_mx(motion.root_quat_w)
    self.root_lin_vel_w = to_mx(motion.root_lin_vel_w)
    self.root_ang_vel_w = to_mx(motion.root_ang_vel_w)
    self.time_step_total = int(motion.time_step_total)

    ends = motion.motion_ends.cpu()
    frames = torch.arange(self.time_step_total + 1)
    # WorldModelEnv._compute_commands: is a frame index one of the clip ends?
    self.is_end = to_mx(torch.isin(frames, ends))
    # goal_window_indices: the last frame of the clip that holds each frame.
    clip = torch.searchsorted(ends, frames, right=True).clamp(max=ends.numel() - 1)
    self.last_valid = to_mx(ends[clip] - 1, mx.int32)

    with torch.no_grad():
      parts = [
        motion.body_state(torch.arange(lo, min(lo + chunk, self.time_step_total)))
        for lo in range(0, self.time_step_total, chunk)
      ]
    self._body_state = tuple(
      to_mx(torch.cat(p).cpu()) for p in zip(*parts, strict=True)
    )

    mx.eval(list(vars(self).values()))

  def body_state(
    self, frames: mx.array
  ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """World positions, quaternions, linear and angular velocities of the
    tracked bodies at ``frames``, as ``MotionLoader.body_state``."""
    return tuple(mx.take(table, frames, axis=0) for table in self._body_state)
