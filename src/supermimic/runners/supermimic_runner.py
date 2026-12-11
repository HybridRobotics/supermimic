# Modified by Hongyi Hao, 2026: optional separate sim device (e.g. sim on cpu, learners on mps), opt-in fp32 Muon Newton-Schulz, the backend option with the hooks the MLX runner overrides, a local run_config.json and metrics.jsonl for each run, and stopping and resuming a run.
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import torch
import tyro
import wandb
from tensordict import TensorDict

from supermimic.device_bridge import on_device
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import StateRepresentation, create_representation
from supermimic.runners.exporter import export_actor_as_onnx
from supermimic.runners.local_run import save_run_config
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.runners.resume import (
  StopRequest,
  drop_rows_from,
  load_optimizer_state,
  load_resume_state,
  save_resume_state,
)
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import download_model_dir, log_model_artifact

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg:
  wandb_project: str = "supermimic"
  run_name: str | None = None
  wandb_run_path: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
  )
  """Fractional slot allocation per task. Must sum to 1.0."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)
  backend: Literal["torch", "mlx"] = "torch"
  """Learning stack: torch, or MLX on Apple silicon (gencoord only; the sim and
  everything else in torch then run on the CPU)."""
  mlx_grad_checkpoint: bool = False
  """MLX only: recompute each imagined step in the policy's backward pass instead
  of storing it. Same gradients, about a tenth of the memory, 30-40% slower."""
  muon_ns_fp32: bool = False
  """Run Muon's Newton-Schulz orthogonalization in float32 instead of torch's
  bfloat16 (slow on CPUs). Off by default, which keeps torch.optim.Muon as is."""


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(
  cfg: SuperMimicRunnerCfg, env: RslRlVecEnvWrapper, device: str
) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  # On the learners' device; a no-op when the env shares it.
  sim_context = SimContext.from_env(env.unwrapped).to(device)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def build_actor(
  cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> MultiEncoderAE:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
  ).to(device)


def load_wandb_checkpoint(wandb_run_path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from another W&B run's world-model bundle."""
  print(f"[INFO] Loading World Model from W&B: {wandb_run_path}")
  run = wandb.Api().run(wandb_run_path)
  wm.load_bundle(
    torch.load(download_model_dir(run) / "world_model.pt", map_location=device)
  )


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class SuperMimicRunner:
  """Trains the world model and the multi-encoder actor.

  Each task owns a contiguous slot of the env batch and its own goal encoder.
  All tasks share the motion-tracking reward.
  """

  cfg: SuperMimicRunnerCfg

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: SuperMimicRunnerCfg,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
    sim_device: str | None = None,
  ):
    """``device`` runs the learners, replay buffer and world model;
    ``sim_device`` (default: ``device``) is where ``env`` was built."""
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device
    self.sim_device = sim_device or device

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=self.sim_device,  # it only accumulates env outputs
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.wandb_run_path is not None:
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    # The env's clip, or a learner-device copy of it when the sim lives elsewhere.
    self.motion = on_device(self.motion_cmd.motion, self.device)

    self._init_wm_training()

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _init_wm_training(self) -> None:
    """Build the replay buffer and the world-model learner."""
    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self.cfg.wm,
      device=self.device,
      muon_ns_fp32=self.cfg.muon_ns_fp32,
    )

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``sample_start``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Replay buffer fields."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    return schema

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict,
    extra_fields: dict[str, torch.Tensor],
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env, write the transition to the replay buffer and queue
    ``actor_td`` for the actor-normalizer update."""
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    # Sim tensors cross to the learner device here (a no-op on one device).
    motion_times = motion_cmd.time_steps.clone().to(self.device)

    raw_actions = actions.detach().clone()
    prev_action = self.action_manager.action.clone().to(self.device)

    next_obs, rewards, dones, extras = self.env.step(actions.to(self.sim_device))

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.sim_device),
    ).to(self.device)
    terminated = dones.to(self.device).bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
      **extra_fields,
    }
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    self._pending_norm_updates.append(
      (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
    )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _create_log_dir(self) -> Path:
    """Create and return a timestamped log directory."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", self.task_id, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path) -> None:
    """Initialize the W&B run and link the registry artifacts."""
    wandb_config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }

    default_name = f"{self.task_id}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      config=wandb_config,
    )

    if self.registry_name:
      api = wandb.Api()
      for name in self.registry_name.split(","):
        name = name.strip()
        if ":" not in name:
          name = name + ":latest"
        print(f"[INFO] Linking registry artifact: {name}")
        artifact = api.artifact(name)
        wandb.run.use_artifact(artifact)

  def _save_run_config(self, log_dir: Path) -> None:
    """Record the settings that rebuild this run (see train.py's ``--resume``)."""
    save_run_config(
      log_dir,
      self.task_id,
      asdict(self.cfg),
      self.motion_cmd.cfg.motion_file,
      num_envs=self.env.num_envs,
      seed=self.env.unwrapped.cfg.seed,
      device=self.device,
      sim_device=None if self.sim_device == self.device else self.sim_device,
    )

  def _cleanup(self) -> None:
    """Close environment and finish W&B run."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    wandb.finish()

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    critic_input_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    self.wm_env = WorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
    )
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()
    self._init_policy_learner(actor, critic)

  def _init_policy_learner(
    self, actor: MultiEncoderAE, critic: torch.nn.Module
  ) -> None:
    policy_cfg = self.cfg.policy
    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor,
        critic,
        self.wm_env,
        policy_cfg,
        device=self.device,
        muon_ns_fp32=self.cfg.muon_ns_fp32,
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor,
        self.wm_env,
        policy_cfg,
        device=self.device,
        muon_ns_fp32=self.cfg.muon_ns_fp32,
      )

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      # It reads sim outputs and steers the sim's motion command (and keeps a
      # float64 accumulator, which MPS lacks), so it lives with the sim.
      device=self.sim_device,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)

      # Pre-step frames; env.step() advances time_steps in place.
      sim_motion_times = self.motion_cmd.time_steps.clone()
      motion_times = sim_motion_times.to(self.device)

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      actions = self.policy_learner.actor(actor_td)

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      self._advance_sim_history(
        next_obs["actor"].to(self.device), dones.to(self.device)
      )
      self._record_env_step(sim_motion_times, rewards, extras)

    self._flush_normalization()
    return self.env.num_envs

  def _record_env_step(
    self, sim_motion_times: torch.Tensor, rewards: torch.Tensor, extras: dict
  ) -> None:
    """Log one env step and feed it to the reset sampler."""
    terminated = self.env.unwrapped.termination_manager.terminated
    self.logger.process_env_step(rewards, terminated, extras)

    if self._sampler is not None:
      # A failure on a step that also times out counts as the time-out.
      manager = self.env.unwrapped.termination_manager
      truncated = manager.time_outs.to(self.sim_device, torch.bool)
      clip_end = manager.get_term("motion_end").to(self.sim_device, torch.bool)
      weights = self._sampler.record(
        sim_motion_times,
        rewards,
        terminated.to(self.sim_device, torch.bool) & ~truncated,
        clip_end,
        truncated & ~clip_end,
      )
      if weights is not None:
        self.motion_cmd.set_sampling_distribution(weights)

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def _sample_start(self) -> TensorDict:
    return sample_start(
      self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
    )

  def _sync_checkpoint_modules(self) -> None:
    """Called before checkpointing, for a backend that trains copies of the torch
    modules."""

  def _load_checkpoint_modules(self) -> None:
    """The reverse, called after the torch modules were loaded."""

  def _optimizers(self) -> dict[str, list]:
    """Every optimizer, by the model it trains."""
    learner = self.policy_learner
    optimizers = {
      "world_model": self.world_model_learner.optimizers,
      "actor": learner.actor_optimizers,
    }
    if isinstance(learner, ActorCriticPolicyLearner):
      optimizers["critic"] = learner.critic_optimizers
    return optimizers

  def _seed(self, seed: int) -> None:
    torch.manual_seed(seed)

  def _resume_state(self, step: int, log_count: int) -> dict[str, Any]:
    """The ``resume.pt`` contents after training step ``step``."""
    critic = getattr(self.policy_learner, "critic", None)
    sampler = self._sampler
    return {
      "backend": self.cfg.backend,
      "step": step,
      "log_count": log_count,
      "tot_timesteps": self.logger.tot_timesteps,
      "tot_time": self.logger.tot_time,
      "world_model": self._wm.bundle(),
      "actor": self.policy_learner.actor.state_dict(),
      "critic": None if critic is None else critic.state_dict(),
      "optimizers": {
        name: [optimizer.state_dict() for optimizer in optimizers]
        for name, optimizers in self._optimizers().items()
      },
      "sampler": None
      if sampler is None
      else {name: getattr(sampler, name) for name in ("value", "count", "effort")},
    }

  def _load_resume_state(self, state: dict[str, Any]) -> None:
    if state["backend"] != self.cfg.backend:
      raise ValueError(
        f"the run was trained with the {state['backend']} backend and cannot be "
        f"resumed with {self.cfg.backend}"
      )
    self._wm.load_bundle(state["world_model"])
    self.policy_learner.actor.load_state_dict(state["actor"])
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      critic.load_state_dict(state["critic"])
    self._load_checkpoint_modules()
    for name, optimizers in self._optimizers().items():
      for optimizer, saved in zip(optimizers, state["optimizers"][name], strict=True):
        load_optimizer_state(optimizer, saved)
    if self._sampler is not None and state["sampler"] is not None:
      for name, saved in state["sampler"].items():
        getattr(self._sampler, name).copy_(saved)
    self.logger.tot_timesteps = state["tot_timesteps"]
    self.logger.tot_time = state["tot_time"]
    # Other random draws than the run's first steps made.
    self._seed(torch.initial_seed() + state["step"])

  def _refill_buffer(self, num_steps: int) -> int:
    """Step the env without training until the replay buffer holds what a run of
    ``num_steps`` steps had in it. Returns the number of transitions."""
    num_steps = min(num_steps, self.cfg.buffer_size)
    if num_steps == 0:
      return 0
    print(f"[INFO] Refilling the replay buffer ({num_steps} steps)...")
    # All envs were just reset together. Spread their time-outs, or a policy that
    # rarely falls would keep them in step.
    ages = torch.randint_like(self.env.episode_length_buf, self.env.max_episode_length)
    self.env.episode_length_buf[:] = ages
    self.logger.cur_episode_length[:] = ages
    return sum(self.step() for _ in range(num_steps))

  def run(self, resume_from: Path | None = None) -> None:
    """Train. ``resume_from`` continues the run saved in that log directory."""
    first_step = log_count = 0
    if resume_from is None:
      log_dir = self._create_log_dir()
    else:
      log_dir = resume_from
      state = load_resume_state(log_dir)
      first_step, log_count = state["step"] + 1, state["log_count"]
      if first_step >= self.cfg.max_iterations:
        raise SystemExit(
          f"[ERROR] {log_dir} has already trained {first_step} steps: raise "
          "--runner.max-iterations to train it further"
        )
      self._load_resume_state(state)
      drop_rows_from(log_dir / "metrics.jsonl", log_count)
      print(f"[INFO] Resuming {log_dir} at step {first_step}")
    self._save_run_config(log_dir)
    self.logger.metrics_path = log_dir / "metrics.jsonl"
    self._init_wandb(log_dir)

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    start_time = time.time()
    num_collected_steps = self._refill_buffer(first_step)
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None
    stop = StopRequest()

    for step in range(first_step, self.cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        starts = (self._sample_start() for _ in range(self.cfg.policy.num_batches))

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update(starts)
        policy_learn_time += time.time() - start_policy_time

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if step % self.cfg.log_interval == 0:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      if step % self.cfg.save_interval == 0 or stop.requested:
        assert wandb.run is not None  # _init_wandb ran before the loop
        # The previous version must be logged before its files are overwritten.
        if upload is not None:
          upload.result()
        world_model_path = str(log_dir / "world_model.pt")
        actor_path = str(log_dir / "actor.pt")
        self._sync_checkpoint_modules()
        torch.save(self._wm.bundle(), world_model_path)
        torch.save(self.policy_learner.actor.state_dict(), actor_path)
        checkpoint_files = [world_model_path, actor_path]
        critic = getattr(self.policy_learner, "critic", None)
        if critic is not None:
          critic_path = str(log_dir / "critic.pt")
          torch.save(critic.state_dict(), critic_path)
          checkpoint_files.append(critic_path)
        save_resume_state(log_dir, self._resume_state(step, log_count))
        # Skip ONNX export on huge datasets.
        if (
          self._representation.actor_obs_mode == "proprio"
          and self.motion.time_step_total <= 15_000
        ):
          checkpoint_files += export_actor_as_onnx(
            actor=self.policy_learner.actor,
            env=self.env.unwrapped,
            path=str(log_dir),
            run_name=wandb.run.name,
            term_widths=self._representation.proprio_term_widths(self._num_actions),
          )
        upload = uploader.submit(log_model_artifact, checkpoint_files)

      if stop.requested:
        print(f"[INFO] Stopped after step {step}. To continue: --resume {log_dir}")
        break

    stop.restore()
    uploader.shutdown()
    self._cleanup()
