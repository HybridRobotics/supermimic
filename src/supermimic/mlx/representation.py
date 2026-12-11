"""The generalized-coordinate state representation and tracking reward on MLX.

Added by Hongyi Hao, 2026. Mirrors ``GenCoordRepresentation`` (and its base
class), ``gencoord_helpers``, the goal-window helpers in
``supermimic.representations`` and ``supermimic.utils.tracking_reward``. It is
built from a bound torch representation, whose constants it copies.

Full state: [root_pos(3), root_quat(4), qj(N), root_lin_vel(3), root_ang_vel(3), vj(N)]
Rep state:  [z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]
Prediction: [dv_b(3), dw_b(3), dvj(N)]
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mlx.core as mx

from supermimic.mlx.bridge import to_mx
from supermimic.mlx.fk import ForwardKinematics
from supermimic.mlx.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_integrate,
  quat_inv,
  quat_mul,
  quat_to_rot6d,
  rotation_error_magnitude,
  small_matmul,
  subtract_frame_transforms,
  yaw_quat,
)
from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES

if TYPE_CHECKING:
  from supermimic.mlx.motion import Motion
  from supermimic.representations import (
    GenCoordRepresentation as TorchGenCoordRepresentation,
  )


def _world_down(like: mx.array) -> mx.array:
  return mx.broadcast_to(mx.array([0.0, 0.0, -1.0]), like.shape)


class GenCoordRepresentation:
  LOSS_GROUPS = ("root_pos", "root_ori", "joint_pos", "joint_vel")

  def __init__(self, rep: TorchGenCoordRepresentation):
    if type(rep).__name__ != "GenCoordRepresentation":
      raise NotImplementedError(
        f"the MLX backend supports the gencoord representation, not {type(rep)}"
      )
    self.num_joints = rep.num_joints
    self.full_state_dim = rep.full_state_dim
    self.rep_state_dim = rep.rep_state_dim
    self.prediction_dim = rep.prediction_dim
    self.dt = float(rep.dt)
    self.substep_coeff = float(rep.substep_coeff)
    self.actor_obs_mode = rep.actor_obs_mode
    self.loss_group_config = dict(rep.LOSS_WEIGHT_CONFIG)
    self.default_joint_pos = to_mx(rep._default_joint_pos)
    self.soft_joint_pos_limits = to_mx(rep._soft_joint_pos_limits)
    self.proprio_noise_bounds = (
      to_mx(rep._proprio_noise_bounds) if self.actor_obs_mode == "proprio" else None
    )
    self.fk = ForwardKinematics(rep.fk)

  # -- layout ---------------------------------------------------------------

  def decompose_rep_state(self, rep_state: mx.array) -> tuple[mx.array, ...]:
    n = self.num_joints
    return (
      rep_state[..., 0:1],
      rep_state[..., 1:4],
      rep_state[..., 4:7],
      rep_state[..., 7:10],
      rep_state[..., 10 : 10 + n],
      rep_state[..., 10 + n : 10 + 2 * n],
    )

  def represent(self, full_state: mx.array) -> mx.array:
    n = self.num_joints
    root_quat = full_state[..., 3:7]
    z = full_state[..., 2:3]
    qj = full_state[..., 7 : 7 + n]
    root_lin_vel = full_state[..., 7 + n : 10 + n]
    root_ang_vel = full_state[..., 10 + n : 13 + n]
    vj = full_state[..., 13 + n : 13 + 2 * n]
    g_b = quat_apply_inverse(root_quat, _world_down(root_lin_vel))
    v_b = quat_apply_inverse(root_quat, root_lin_vel)
    w_b = quat_apply_inverse(root_quat, root_ang_vel)
    return mx.concatenate([z, g_b, v_b, w_b, qj, vj], axis=-1)

  def extract_aux_state(self, full_state: mx.array) -> mx.array:
    return full_state[..., :7]

  def joint_state(self, rep_state: mx.array) -> mx.array:
    *_, qj, vj = self.decompose_rep_state(rep_state)
    return mx.concatenate([qj, vj], axis=-1)

  # -- dynamics -------------------------------------------------------------

  def apply_prediction(
    self,
    aux_state: mx.array,
    curr_rep_state: mx.array,
    prediction: mx.array,
    dt: float,
  ) -> tuple[mx.array, mx.array]:
    n, c = self.num_joints, self.substep_coeff
    _, _, v_b, w_b, qj, vj = self.decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + n]

    next_v_cur = v_b + dv_b
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    next_g_b = quat_apply_inverse(next_root_quat, _world_down(v_global))

    next_aux = mx.concatenate([next_root_pos, next_root_quat], axis=-1)
    next_rep = mx.concatenate(
      [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
      axis=-1,
    )
    return next_aux, next_rep

  def loss_blocks(
    self, rep_state: mx.array, aux_state: mx.array
  ) -> dict[str, mx.array]:
    *_, joint_pos, joint_vel = self.decompose_rep_state(rep_state)
    rot = matrix_from_quat(aux_state[..., 3:7])
    rot = rot.reshape(*rot.shape[:-2], 9)
    return {
      "root_pos": aux_state[..., :3],
      "root_ori": rot * math.sqrt(0.5),
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
    }

  # -- sensors --------------------------------------------------------------

  def compute_wm_obs(self, rep_state: mx.array, joint_state: mx.array) -> mx.array:
    _, g_b, _, w_b, _, _ = self.decompose_rep_state(rep_state)
    n = self.num_joints
    qj, vj = joint_state[..., :n], joint_state[..., n:]
    return mx.concatenate([g_b, w_b, qj - self.default_joint_pos, vj], axis=-1)

  def add_proprio_noise(self, obs: mx.array, uniform: mx.array) -> mx.array:
    """``obs`` plus the jitter torch draws as ``torch.rand_like(obs)``; here the
    caller supplies that U[0, 1) draw as ``uniform``."""
    return obs + mx.stop_gradient((uniform * 2 - 1) * self.proprio_noise_bounds)

  def compute_actor_sensor(
    self,
    rep_state: mx.array,
    joint_state: mx.array | None = None,
    last_action: mx.array | None = None,
    sim_actor_obs: mx.array | None = None,
    uniform: mx.array | None = None,
  ) -> mx.array:
    """``rep_state`` in rep_state mode; else the proprio sensor (``sim_actor_obs``
    or synthesized), noised when ``uniform`` is given."""
    if self.actor_obs_mode == "rep_state":
      return rep_state
    if sim_actor_obs is not None:
      obs = sim_actor_obs
    else:
      obs = self.compute_wm_obs(rep_state, joint_state)
      obs = mx.concatenate([obs, last_action], axis=-1)
    return obs if uniform is None else self.add_proprio_noise(obs, uniform)

  # -- goals ----------------------------------------------------------------

  def compute_wm_goal(
    self, motion: Motion, motion_times: mx.array, aux_state: mx.array
  ) -> tuple[mx.array, mx.array]:
    """``(wm_goal, actor_goal)``, as ``StateRepresentation.compute_wm_goal``."""
    offsets = mx.arange(NUM_GOAL_FRAMES, dtype=mx.int32) * GOAL_FRAME_STRIDE
    last_valid = mx.take(motion.last_valid, motion_times)
    idx = mx.minimum(motion_times[:, None] + offsets, last_valid[:, None])
    frames = mx.concatenate(
      [mx.take(motion.joint_pos, idx, axis=0), mx.take(motion.joint_vel, idx, axis=0)],
      axis=-1,
    )
    content = frames.reshape(frames.shape[0], -1)
    target_pos = mx.take(motion.root_pos_w, idx, axis=0)
    target_quat = mx.take(motion.root_quat_w, idx, axis=0)
    num_envs, num_frames = target_pos.shape[:2]
    root_pos = mx.broadcast_to(aux_state[:, None, :3], (num_envs, num_frames, 3))
    root_quat = mx.broadcast_to(aux_state[:, None, 3:7], (num_envs, num_frames, 4))
    rel_pos, rel_ori_w = subtract_frame_transforms(
      root_pos.reshape(-1, 3),
      root_quat.reshape(-1, 4),
      target_pos.reshape(-1, 3),
      target_quat.reshape(-1, 4),
    )
    rel_pos = rel_pos.reshape(num_envs, -1)
    rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, -1)
    wm_goal = mx.concatenate([content, rel_pos, rel_ori], axis=-1)
    actor_goal = mx.concatenate([content, rel_ori], axis=-1)
    return wm_goal, actor_goal

  # -- reward ---------------------------------------------------------------

  def world_frame_bodies(
    self, aux_state: mx.array, rep_state: mx.array
  ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    _, _, v_b, w_b, qj, vj = self.decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    pos, quat, lin_vel, ang_vel = self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    return pos, matrix_from_quat(quat), lin_vel, ang_vel

  def compute_wm_reward_from_reference(
    self,
    next_rep_state: mx.array,
    next_aux_state: mx.array,
    next_joint_state: mx.array,
    action: mx.array,
    last_action: mx.array,
    target_body_pos_w: mx.array,
    target_body_quat_w: mx.array,
    target_body_lin_vel_w: mx.array,
    target_body_ang_vel_w: mx.array,
  ) -> mx.array:
    return tracking_reward(
      next_aux_state,
      *self.world_frame_bodies(next_aux_state, next_rep_state),
      next_joint_state,
      action,
      last_action,
      target_body_pos_w,
      target_body_quat_w,
      target_body_lin_vel_w,
      target_body_ang_vel_w,
      self.soft_joint_pos_limits,
      self.dt,
    )


def _reanchor_targets(
  target_pos: mx.array,
  target_quat: mx.array,
  target_lin_vel: mx.array,
  target_ang_vel: mx.array,
  aux_state: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
  delta_pos = mx.concatenate([aux_state[..., :2], target_pos[..., 0, 2:3]], axis=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  )[..., None, :, :]

  def rotate(vec: mx.array) -> mx.array:
    return small_matmul(delta_mat, vec[..., None])[..., 0]

  tgt_pos = delta_pos[..., None, :] + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def tracking_reward(
  aux_state: mx.array,
  pred_pos: mx.array,
  pred_rot_mat: mx.array,
  pred_lin_vel: mx.array,
  pred_ang_vel: mx.array,
  joint_state: mx.array,
  action: mx.array,
  last_action: mx.array,
  target_pos: mx.array,
  target_quat: mx.array,
  target_lin_vel: mx.array,
  target_ang_vel: mx.array,
  soft_joint_pos_limits: mx.array,
  dt: float,
) -> mx.array:
  """``supermimic.utils.tracking_reward.tracking_reward``."""
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )
  terms = [
    (mx.square(pred_pos[..., 0, :] - target_pos[..., 0, :]).sum(-1), 0.5, 0.3),
    (
      mx.square(
        rotation_error_magnitude(
          pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
        )
      ),
      0.5,
      0.4,
    ),
    (mx.square(pred_pos - tgt_pos).sum(-1).mean(-1), 1.0, 0.3),
    (mx.square(rotation_error_magnitude(pred_rot_mat, tgt_mat)).mean(-1), 1.0, 0.4),
    (mx.square(pred_lin_vel - tgt_lin_vel).sum(-1).mean(-1), 1.0, 1.0),
    (mx.square(pred_ang_vel - tgt_ang_vel).sum(-1).mean(-1), 1.0, 3.14),
  ]
  reward = 0
  for err, w, std in terms:
    reward = reward + w * mx.exp(-err / std**2)
  action_rate = mx.square(action - last_action).sum(-1)
  joint_pos = joint_state[..., : joint_state.shape[-1] // 2]
  lo, hi = soft_joint_pos_limits[..., 0], soft_joint_pos_limits[..., 1]
  joint_limit = (mx.maximum(lo - joint_pos, 0.0) + mx.maximum(joint_pos - hi, 0.0)).sum(
    -1
  )
  return dt * (reward - 0.1 * action_rate - 2.0 * joint_limit)
