"""The differentiable world-model env on MLX.

Added by Hongyi Hao, 2026. Mirrors ``supermimic.envs.world_model_env`` with the
env state held in a plain dict that ``reset`` returns and ``step`` threads
through, so a whole imagined rollout is one traceable function.

The torch env draws its noise with ``torch.rand_like`` inside: the velocity
command jitter in ``_update_goal`` and, in proprio mode, the sensor jitter. Here
the caller passes those U[0, 1) draws in (see :meth:`WorldModelEnv.draw_noise`),
so the learners can draw them up front and the parity tests can feed both
backends the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

from supermimic.mlx.math import quat_apply_inverse
from supermimic.mlx.models import dynamics_forward

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.mlx.bridge import Params
  from supermimic.mlx.motion import Motion
  from supermimic.mlx.representation import GenCoordRepresentation
  from supermimic.tasks.task_spec import VelocityTaskCfg

State = dict[str, mx.array]
Noise = dict[str, mx.array]


class VelocityTask:
  """``make_velocity_task``'s training goal: the motion's centered-mean root
  velocity in the body frame, jittered and clamped to the command ranges."""

  name = "velocity"

  def __init__(self, cfg: VelocityTaskCfg):
    self.lo = mx.array(
      [cfg.lin_vel_x_range[0], cfg.lin_vel_y_range[0], cfg.ang_vel_z_range[0]]
    )
    self.hi = mx.array(
      [cfg.lin_vel_x_range[1], cfg.lin_vel_y_range[1], cfg.ang_vel_z_range[1]]
    )
    self.noise_half = mx.array(cfg.command_noise)
    self.window_frames = cfg.window_frames

  def _centered_mean(self, track: mx.array, motion_times: mx.array) -> mx.array:
    if self.window_frames <= 1:
      return mx.take(track, motion_times, axis=0)
    half = self.window_frames // 2
    offsets = mx.arange(self.window_frames, dtype=motion_times.dtype) - half
    idx = mx.clip(motion_times[:, None] + offsets, 0, track.shape[0] - 1)
    return mx.take(track, idx, axis=0).mean(axis=1)

  def extract(
    self, motion: Motion, motion_times: mx.array, aux_state: mx.array, uniform: mx.array
  ) -> mx.array:
    quat = aux_state[:, 3:7]
    v_b = quat_apply_inverse(
      quat, self._centered_mean(motion.root_lin_vel_w, motion_times)
    )
    w_b = quat_apply_inverse(
      quat, self._centered_mean(motion.root_ang_vel_w, motion_times)
    )
    cmd = mx.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], axis=-1)
    noise = (uniform * 2 - 1) * self.noise_half
    return mx.clip(cmd + noise, self.lo, self.hi)


@dataclass(frozen=True)
class TerminationCfg:
  anchor_index: int
  anchor_pos_threshold: float
  anchor_ori_threshold: float
  softness: float

  @staticmethod
  def from_env(env: RslRlVecEnvWrapper, softness: float) -> TerminationCfg:
    if softness <= 0.0:
      raise ValueError(f"termination_softness must be positive, got {softness}")
    terms = env.cfg.terminations
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    return TerminationCfg(
      anchor_index=motion_cmd.motion_anchor_body_index,
      anchor_pos_threshold=terms["anchor_pos"].params["threshold"],
      anchor_ori_threshold=terms["anchor_ori"].params["threshold"],
      softness=softness,
    )


def max_step_reward(env: RslRlVecEnvWrapper) -> float:
  """The analytic per-step reward ceiling (positive weights, dt-scaled)."""
  return env.unwrapped.step_dt * sum(
    term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
  )


class WorldModelEnv:
  """Imagined rollouts through the learned dynamics. ``tasks`` are the active
  non-motion tasks (``task_specs[1:]`` of the torch env); the motion task's
  goal is always present."""

  def __init__(
    self,
    representation: GenCoordRepresentation,
    motion: Motion,
    tasks: list[VelocityTask],
    history_length: int,
    termination: TerminationCfg,
    max_step_reward: float,
  ):
    self.representation = representation
    self.motion = motion
    self.tasks = tasks
    self.history_length = history_length
    self.termination = termination
    self.max_step_reward = max_step_reward

  @property
  def proprio(self) -> bool:
    return self.representation.actor_obs_mode == "proprio"

  def draw_noise(self, batch: int, sensor_dim: int, steps: int) -> list[Noise]:
    """Fresh U[0, 1) draws for one rollout: ``reset``'s, then one per ``step``."""
    shapes: dict[str, tuple[int, ...]] = {
      f"goal_{task.name}": (batch, 3) for task in self.tasks
    }
    if self.proprio:
      shapes["sensor"] = (batch, sensor_dim)
    reset_shapes = dict(shapes)
    if self.history_length > 1:
      reset_shapes["warm"] = (batch, self.history_length - 1, sensor_dim)
    return [
      {name: mx.random.uniform(shape=shape) for name, shape in group.items()}
      for group in [reset_shapes] + [shapes] * steps
    ]

  def reset(self, batch: dict[str, mx.array], noise: Noise) -> tuple[State, dict]:
    rep = self.representation
    full_states = batch["state"]
    state: State = {
      "aux": mx.stop_gradient(rep.extract_aux_state(full_states)),
      "rep": mx.stop_gradient(rep.represent(full_states)),
      "last_actions": mx.stop_gradient(batch["prev_action"]),
      "sim_ctx": batch["sim_ctx"],
      "motion_times": batch["motion_time"],
    }
    state["joint"] = rep.joint_state(state["rep"])
    self._update_goal(state, noise)
    if self.history_length > 1:
      state["past"] = self._warmstart_past_sensors(batch, noise["warm"])
    state["latest"] = self._synth_sensor(state, noise)[:, None]
    return state, self.get_observations(state)

  def step(
    self,
    dyn_params: Params,
    dyn_buffers: Params,
    state: State,
    actions: mx.array,
    noise: Noise,
  ) -> tuple[State, dict, mx.array, mx.array]:
    """``(state, obs, reward, term_prob)``; scores the post-step state against
    the pre-step reference frame."""
    rep = self.representation
    aux, rep_state = dynamics_forward(
      dyn_params,
      dyn_buffers,
      rep,
      state["rep"],
      actions,
      state["aux"],
      state["sim_ctx"],
    )
    joint = rep.joint_state(rep_state)
    ref = state["ref"]
    term_prob = self._compute_term_prob(aux, ref[0], ref[1])
    rewards = rep.compute_wm_reward_from_reference(
      rep_state, aux, joint, actions, state["last_actions"], *ref
    )
    new: State = {
      "aux": aux,
      "rep": rep_state,
      "joint": joint,
      "last_actions": actions,
      "sim_ctx": state["sim_ctx"],
      "motion_times": self._next_motion_times(state["motion_times"]),
    }
    self._update_goal(new, noise)
    if self.history_length > 1:
      new["past"] = mx.concatenate([state["past"][:, 1:], state["latest"]], axis=1)
    new["latest"] = self._synth_sensor(new, noise)[:, None]
    return new, self.get_observations(new), rewards, term_prob

  def get_observations(self, state: State) -> dict[str, mx.array]:
    history = state["latest"]
    if self.history_length > 1:
      history = mx.concatenate([state["past"], history], axis=1)
    critic = mx.concatenate([state["rep"], state["wm_goal"], state["sim_ctx"]], axis=-1)
    obs = {"history": history, "critic": critic}
    obs.update({f"goal_{k}": v for k, v in state["goals"].items()})
    return obs

  def _synth_sensor(self, state: State, noise: Noise) -> mx.array:
    return self.representation.compute_actor_sensor(
      state["rep"],
      joint_state=state["joint"],
      last_action=state["last_actions"],
      uniform=noise.get("sensor"),
    )

  def _compute_term_prob(
    self, aux_state: mx.array, ref_body_pos_w: mx.array, ref_body_quat_w: mx.array
  ) -> mx.array:
    term = self.termination
    anchor_pos_w = ref_body_pos_w[:, term.anchor_index]
    anchor_quat_w = ref_body_quat_w[:, term.anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = mx.abs(anchor_pos_w[..., 2] - root_pos[..., 2])
    ref_gravity_z = 2 * mx.square(anchor_quat_w[..., 1:3]).sum(-1) - 1.0
    root_gravity_z = 2 * mx.square(root_quat[..., 1:3]).sum(-1) - 1.0
    tilt_error = mx.abs(ref_gravity_z - root_gravity_z)
    normalized_error = mx.maximum(
      height_error / term.anchor_pos_threshold,
      tilt_error / term.anchor_ori_threshold,
    )
    return mx.sigmoid((normalized_error - 1.0) / term.softness)

  def _next_motion_times(self, motion_times: mx.array) -> mx.array:
    """One frame on, held at clip ends (``_compute_commands``)."""
    nxt = motion_times + 1
    return mx.where(mx.take(self.motion.is_end, nxt), motion_times, nxt)

  def _update_goal(self, state: State, noise: Noise) -> None:
    times, aux = state["motion_times"], state["aux"]
    state["ref"] = self.motion.body_state(times)
    wm_goal, actor_goal = self.representation.compute_wm_goal(self.motion, times, aux)
    state["wm_goal"] = wm_goal
    goals = {"motion": actor_goal}
    for task in self.tasks:
      goals[task.name] = task.extract(
        self.motion, times, aux, noise[f"goal_{task.name}"]
      )
    state["goals"] = goals

  def _warmstart_past_sensors(
    self, batch: dict[str, mx.array], uniform: mx.array
  ) -> mx.array:
    noisy = self.representation.add_proprio_noise(
      batch["sensor_window"][:, :-1], uniform
    )
    pad = batch["pad_mask"][:, :-1]
    first_real = mx.argmax((~pad).astype(mx.int32), axis=1)
    shared = mx.take_along_axis(noisy, first_real[:, None, None], axis=1)
    return mx.where(pad[..., None], shared, noisy)
