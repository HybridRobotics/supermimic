"""The training loop with the learning stack on MLX.

Added by Hongyi Hao, 2026. ``SuperMimicRunner`` still builds the env and the
torch modules (on the CPU, so a seed gives the same initial weights on either
backend) and runs the loop; this subclass trains MLX copies of those modules. Sim
tensors become MLX arrays in :meth:`MlxSuperMimicRunner.step` and actions go
back; nothing else crosses. Before a checkpoint the MLX weights are copied into
the torch modules, so checkpoints, ONNX export and ``play.py`` are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import mlx.core as mx
import torch
import torch.nn as nn

from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.mlx.bridge import (
  ModelState,
  Params,
  load_module_state,
  module_state,
  to_mx,
  to_torch,
)
from supermimic.mlx.learners import (
  ActorCriticPolicyLearner,
  Batch,
  BpttPolicyLearner,
  Logs,
  WorldModelLearner,
)
from supermimic.mlx.models import MultiEncoderAE
from supermimic.mlx.motion import Motion
from supermimic.mlx.replay_buffer import ReplayBuffer, sample_start
from supermimic.mlx.representation import GenCoordRepresentation
from supermimic.mlx.world_model_env import (
  Noise,
  TerminationCfg,
  VelocityTask,
  WorldModelEnv,
)
from supermimic.models import MultiEncoderAE as TorchMultiEncoderAE
from supermimic.runners.supermimic_runner import SuperMimicRunner


@dataclass
class _Learner:
  """What ``SuperMimicRunner.run`` needs of a learner: ``update``, and the torch
  modules it checkpoints."""

  update_fn: Callable[[Iterable[Batch]], Logs]
  actor: nn.Module | None = None
  critic: nn.Module | None = None

  def update(self, batches: Iterable[Batch]) -> dict[str, float]:
    # The floats wait for the GPU, so the loop's timers cover the whole update.
    return {k: v.item() for k, v in self.update_fn(batches).items()}


class MlxSuperMimicRunner(SuperMimicRunner):
  def __init__(self, env, cfg, *args, **kwargs):
    if cfg.representation != "gencoord":
      raise NotImplementedError(
        f"--runner.backend mlx supports gencoord, not {cfg.representation}"
      )
    # The run's seed: mjlab seeds torch from the env config.
    mx.random.seed(torch.initial_seed() % 2**32)
    super().__init__(env, cfg, *args, **kwargs)

  # -- construction ------------------------------------------------------------

  def _init_wm_training(self) -> None:
    self._mx_rep = GenCoordRepresentation(self._representation)
    self._mx_motion = Motion(self.motion)
    self._dynamics_state = ModelState.from_torch(self._dynamics)
    self.replay_buffer = ReplayBuffer(
      self._buffer_schema(), self.cfg.buffer_size, self.env.num_envs
    )
    self._wm_learner = WorldModelLearner(
      self._dynamics_state, self._mx_rep, self.cfg.wm
    )
    self.world_model_learner = _Learner(self._wm_learner.update)

  def _init_policy_learner(self, actor: TorchMultiEncoderAE, critic: nn.Module) -> None:
    cfg = self.cfg
    names = [ts.name for ts in self._active_task_specs]
    self._mx_wm_env = WorldModelEnv(
      self._mx_rep,
      self._mx_motion,
      [VelocityTask(cfg.tasks.velocity)] if "velocity" in names else [],
      cfg.history_length,
      TerminationCfg.from_env(self.env, cfg.termination_softness),
      self.wm_env.max_step_reward,
    )
    self._mx_actor = MultiEncoderAE(actor)
    self._actor_state = ModelState.from_torch(actor)
    self._critic_state = ModelState.from_torch(critic)
    args = self._mx_actor, self._actor_state
    if isinstance(cfg.policy, ActorCriticPolicyLearnerCfg):
      learner: BpttPolicyLearner = ActorCriticPolicyLearner(
        *args,
        self._critic_state,
        self._dynamics_state,
        self._mx_wm_env,
        cfg.policy,
        cfg.mlx_grad_checkpoint,
      )
      self.policy_learner = _Learner(learner.update, actor, critic)
    else:
      learner = BpttPolicyLearner(
        *args,
        self._dynamics_state,
        self._mx_wm_env,
        cfg.policy,
        cfg.mlx_grad_checkpoint,
      )
      self.policy_learner = _Learner(learner.update, actor)
    self._mx_policy_learner = learner
    self._torch_actor, self._torch_critic = actor, critic
    self._act = mx.compile(self._sim_policy)

  # -- collection --------------------------------------------------------------

  def _seed_sim_history(self) -> None:
    if self.cfg.history_length == 1:
      return
    seed = self._noised_sensor(self.env.get_observations()["actor"])
    self._sim_history = mx.repeat(seed[:, None], self.cfg.history_length, axis=1)
    mx.eval(self._sim_history)

  def _noised_sensor(self, sensor: torch.Tensor) -> mx.array:
    obs = to_mx(sensor)
    return self._mx_rep.add_proprio_noise(obs, mx.random.uniform(shape=obs.shape))

  def _sim_policy(
    self,
    params: Params,
    buffers: Params,
    states: mx.array,
    motion_times: mx.array,
    history: mx.array | None,
    noise: Noise,
  ) -> tuple[mx.array, Batch]:
    """The actor on sim states: ``(actions, its obs)``. ``history`` is the sensor
    window, or None for rep_state mode."""
    rep = self._mx_rep
    aux = rep.extract_aux_state(states)
    if history is None:
      history = rep.represent(states)[:, None]
    _, goal = rep.compute_wm_goal(self._mx_motion, motion_times, aux)
    obs = {"history": history, "goal_motion": goal}
    for task in self._mx_wm_env.tasks:
      key = f"goal_{task.name}"
      obs[key] = task.extract(self._mx_motion, motion_times, aux, noise[key])
    actions, _ = self._mx_actor(params, buffers, obs, training=False)
    return actions, obs

  def step(self) -> int:
    num_envs = self.env.num_envs
    proprio = self.cfg.actor_obs == "proprio"
    with torch.inference_mode():
      obs = self.env.get_observations()
      # Pre-step frames; env.step() advances time_steps in place.
      sim_motion_times = self.motion_cmd.time_steps.clone()
      if int(sim_motion_times.max()) >= self._mx_motion.time_step_total:
        # MLX does not bounds-check gathers: a bad index would crash or misread.
        raise IndexError("a motion frame is past the end of the reference motion")
      states = to_mx(obs["full_state"])
      motion_times = to_mx(sim_motion_times, mx.int32)
      sim_ctx = to_mx(self._sim_context.read(self.env.unwrapped))

      history = None
      if proprio and self.cfg.history_length > 1:
        history = self._sim_history
      elif proprio:
        history = self._noised_sensor(obs["actor"])[:, None]
      noise = {
        f"goal_{t.name}": mx.random.uniform(shape=(num_envs, 3))
        for t in self._mx_wm_env.tasks
      }
      state = self._actor_state
      actions, actor_obs = self._act(
        state.params, state.buffers, states, motion_times, history, noise
      )
      mx.eval(actions, actor_obs)

      fields = {
        "state": states,
        "action": actions,
        "prev_action": to_mx(self.action_manager.action),
        "motion_time": motion_times,
        "sim_ctx": sim_ctx,
      }
      if self._stores_actor_obs:
        fields["actor_obs"] = to_mx(obs["actor"])

      next_obs, rewards, dones, extras = self.env.step(to_torch(actions))

      truncated = extras.get("time_outs", torch.zeros(num_envs, dtype=torch.bool))
      fields["truncated"] = to_mx(truncated.bool())
      fields["terminated"] = to_mx(dones.bool() & ~truncated.bool())
      self.replay_buffer.insert(fields)
      if self.cfg.history_length > 1:
        self._advance_sim_history(next_obs["actor"], dones)
      self._record_env_step(sim_motion_times, rewards, extras)

    # The normalizers, from this step's states, raw actions and actor inputs.
    self._wm_learner.update_normalization(states, actions)
    state.buffers = self._mx_actor.update_normalization(state.buffers, actor_obs)
    mx.eval(state.buffers)
    return num_envs

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    sensor = self._noised_sensor(next_actor)[:, None]
    shifted = mx.concatenate([self._sim_history[:, 1:], sensor], axis=1)
    reset = to_mx(dones.bool())[:, None, None]
    self._sim_history = mx.where(reset, sensor, shifted)
    mx.eval(self._sim_history)

  # -- loop hooks --------------------------------------------------------------

  def _sample_start(self) -> Batch:
    return sample_start(
      self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
    )

  def _model_pairs(self) -> Iterator[tuple[nn.Module, ModelState]]:
    """Each torch module and the MLX copy that is trained."""
    yield self._dynamics, self._dynamics_state
    yield self._torch_actor, self._actor_state
    yield self._torch_critic, self._critic_state

  def _sync_checkpoint_modules(self) -> None:
    for module, state in self._model_pairs():
      load_module_state(module, state.params, state.buffers)

  def _load_checkpoint_modules(self) -> None:
    for module, state in self._model_pairs():
      state.params, state.buffers = module_state(module)

  def _optimizers(self) -> dict[str, list]:
    learner = self._mx_policy_learner
    optimizers = {
      "world_model": [self._wm_learner.optimizers],
      "actor": [learner.actor_optimizers],
    }
    if isinstance(learner, ActorCriticPolicyLearner):
      optimizers["critic"] = [learner.critic_optimizers]
    return optimizers

  def _seed(self, seed: int) -> None:
    super()._seed(seed)
    mx.random.seed(seed % 2**32)
