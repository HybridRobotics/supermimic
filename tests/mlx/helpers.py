"""Shared helpers for the torch-vs-MLX parity tests (added by Hongyi Hao, 2026).

The default check is a relative Frobenius error ``||mlx - torch|| / ||torch||
<= 1e-5`` per tensor; tests that need a looser bound say why next to it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.envs.world_model_env import WorldModelEnv as TorchWorldModelEnv
from supermimic.mlx.bridge import to_mx
from supermimic.mlx.motion import Motion
from supermimic.mlx.representation import (
  GenCoordRepresentation as MlxGenCoordRepresentation,
)
from supermimic.mlx.world_model_env import (
  TerminationCfg,
  VelocityTask,
  max_step_reward,
)
from supermimic.mlx.world_model_env import WorldModelEnv as MlxWorldModelEnv
from supermimic.models import Dynamics, _CudaGraphNormalization
from supermimic.representations import (
  GOAL_REL_ORI_DIM,
  GOAL_REL_POS_DIM,
  NUM_GOAL_FRAMES,
  GenCoordRepresentation,
  create_representation,
)
from supermimic.tasks.task_spec import TasksCfg, resolve_task_specs

RTOL = 1e-5
NUM_JOINTS = 29
SIM_CTX_DIM = 3
G1_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
ANCHOR_INDEX = G1_BODIES.index("torso_link")


def as_np(x) -> np.ndarray:
  if isinstance(x, torch.Tensor):
    return x.detach().cpu().double().numpy()
  return np.array(x.astype(mx.float32) if x.dtype == mx.bool_ else x).astype(np.float64)


def rel_err(got, want) -> float:
  got, want = as_np(got), as_np(want)
  assert got.shape == want.shape, (got.shape, want.shape)
  scale = np.linalg.norm(want)
  diff = np.linalg.norm(got - want)
  return float(diff / scale) if scale > 0 else float(diff)


def assert_close(got, want, rtol: float = RTOL, what: str = "") -> None:
  err = rel_err(got, want)
  assert err <= rtol, f"{what} relative error {err:.2e} > {rtol:.0e}"


def assert_tree_close(got: dict, want: dict, rtol: float = RTOL) -> None:
  assert set(got) == set(want), set(got) ^ set(want)
  worst = max((rel_err(got[k], want[k]), k) for k in want)
  assert worst[0] <= rtol, f"{worst[1]}: relative error {worst[0]:.2e} > {rtol:.0e}"


@functools.cache
def g1_fk() -> ForwardKinematics:
  """The G1 tracking task's forward kinematics (14 tracked bodies)."""
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  hinge = [
    j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  names = [model.body(i).name for i in range(1, model.nbody)]
  rows = torch.tensor([names.index(n) for n in G1_BODIES])
  return ForwardKinematics(
    model,
    torch.arange(1, model.nbody),
    torch.tensor(model.jnt_qposadr[hinge]),
    rows,
  )


def random_quat(gen: torch.Generator, *shape: int) -> torch.Tensor:
  q = torch.randn(*shape, 4, generator=gen)
  return q / q.norm(dim=-1, keepdim=True)


def tilted_quat(gen: torch.Generator, *shape: int, tilt: float = 0.15):
  """Mostly upright root orientations with random yaw."""
  yaw = torch.rand(*shape, generator=gen) * 2 * torch.pi
  axis = torch.randn(*shape, 3, generator=gen) * tilt
  axis[..., 2] += 1.0
  axis = axis / axis.norm(dim=-1, keepdim=True)
  q = torch.cat(
    [torch.cos(yaw / 2)[..., None], torch.sin(yaw / 2)[..., None] * axis], -1
  )
  return q / q.norm(dim=-1, keepdim=True)


def random_full_state(gen: torch.Generator, *shape: int) -> torch.Tensor:
  """Plausible G1 gencoord full states."""
  n = NUM_JOINTS
  root_pos = torch.randn(*shape, 3, generator=gen) * 0.3
  root_pos[..., 2] += 0.8
  quat = tilted_quat(gen, *shape)
  qj = torch.randn(*shape, n, generator=gen) * 0.5
  lin = torch.randn(*shape, 3, generator=gen) * 0.7
  ang = torch.randn(*shape, 3, generator=gen) * 1.0
  vj = torch.randn(*shape, n, generator=gen) * 2.0
  return torch.cat([root_pos, quat, qj, lin, ang, vj], -1)


def make_motion(num_frames: int = 90, ends: tuple[int, ...] = (37, 90)):
  """A two-clip MotionLoader on the G1 skeleton, built without files: each clip
  sways smoothly about its own pose, so a rollout can track it for a while."""
  gen = torch.Generator().manual_seed(7)
  motion = MotionLoader.__new__(MotionLoader)
  n = NUM_JOINTS
  clip = torch.searchsorted(torch.tensor(ends), torch.arange(num_frames), right=True)
  pose = random_full_state(gen, len(ends))[clip]
  t = torch.arange(num_frames)[:, None] * 0.02

  def sway(dim: int, amplitude: float) -> torch.Tensor:
    freq, phase = torch.rand(2, 1, dim, generator=gen) * torch.tensor([[[6.0]]])
    return amplitude * torch.sin(freq * t + phase)

  quat = pose[:, 3:7] + sway(4, 0.03)
  motion.root_pos_w = pose[:, :3] + sway(3, 0.03)
  motion.root_quat_w = quat / quat.norm(dim=-1, keepdim=True)
  motion.joint_pos = pose[:, 7 : 7 + n] * 0.5 + sway(n, 0.1)
  motion.root_lin_vel_w = sway(3, 0.3)
  motion.root_ang_vel_w = sway(3, 0.3)
  motion.joint_vel = sway(n, 0.5)
  motion.fk = g1_fk()
  motion.fps = 50.0
  motion.time_step_total = num_frames
  motion.motion_ends = torch.tensor(ends, dtype=torch.long)
  motion.motion_names = [f"clip{i}" for i in range(len(ends))]
  return motion


def make_torch_representation(actor_obs_mode: str = "rep_state"):
  """A torch GenCoordRepresentation bound by hand (no env)."""
  gen = torch.Generator().manual_seed(3)
  default = torch.randn(NUM_JOINTS, generator=gen) * 0.2
  rep = create_representation(
    "gencoord",
    13 + 2 * NUM_JOINTS,
    NUM_JOINTS,
    dt=0.02,
    decimation=4,
    default_joint_pos=default,
    actor_obs_mode=actor_obs_mode,
  )
  lo = default - 1.0 - torch.rand(NUM_JOINTS, generator=gen)
  hi = default + 1.0 + torch.rand(NUM_JOINTS, generator=gen)
  rep._soft_joint_pos_limits = torch.stack([lo, hi], -1)
  rep.fk = g1_fk()
  return rep


def assert_as_accurate_as_torch(
  got, torch32, torch64, factor: float = 4.0, what: str = ""
) -> None:
  """For ill-conditioned quantities, where float32 rounding alone moves the
  result by more than ``RTOL`` (acos near +-1, long BPTT chains): MLX must be
  within ``RTOL`` of the float64 torch result, or no more than ``factor`` times
  as far from it as torch's own float32 result is."""
  ref = rel_err(torch32, torch64)
  err = rel_err(got, torch64)
  bound = max(RTOL, factor * ref)
  assert err <= bound, (
    f"{what} MLX error vs float64 {err:.2e} > {bound:.2e} "
    f"(torch float32 error {ref:.2e})"
  )


# ---------------------------------------------------------------------------
# A torch world-model env and its MLX twin
# ---------------------------------------------------------------------------


@dataclass
class WmSetup:
  rep: GenCoordRepresentation
  dynamics: Dynamics
  env: TorchWorldModelEnv
  m_rep: MlxGenCoordRepresentation
  m_env: MlxWorldModelEnv
  task_specs: list
  sensor_dim: int


def warm_normalizers(module: torch.nn.Module, gen: torch.Generator) -> None:
  """Give every normalizer of ``module`` non-trivial statistics."""
  for norm in module.modules():
    if isinstance(norm, _CudaGraphNormalization):
      norm.train()
      for _ in range(3):
        norm.update(torch.randn(50, norm._mean.shape[-1], generator=gen) * 2 + 0.5)
      norm.eval()


def make_dynamics(rep, hidden_dims=(64, 64, 64), seed: int = 2) -> Dynamics:
  torch.manual_seed(seed)
  gen = torch.Generator().manual_seed(seed)
  scale = torch.rand(1, NUM_JOINTS, generator=gen) * 0.3 + 0.2
  offset = torch.randn(1, NUM_JOINTS, generator=gen) * 0.1
  dyn = Dynamics(rep, NUM_JOINTS, SIM_CTX_DIM, scale, offset, hidden_dims=hidden_dims)
  warm_normalizers(dyn, gen)
  dyn.requires_grad_(False)
  # Gentle untrained dynamics: full-size random ones end every rollout in ~5 steps.
  dyn.mlp[-1].weight.mul_(0.05)
  dyn.mlp[-1].bias.mul_(0.05)
  return dyn


def make_wm_setup(
  velocity: bool = False, obs_mode: str = "rep_state", history_length: int = 1
) -> WmSetup:
  rep, motion = make_torch_representation(obs_mode), make_motion()
  dynamics = make_dynamics(rep)
  env = MagicMock()
  term = env.unwrapped.command_manager.get_term.return_value
  term.motion, term.motion_anchor_body_index = motion, ANCHOR_INDEX
  env.unwrapped.step_dt = 0.02
  env.cfg.rewards = {"track": SimpleNamespace(weight=5.0)}
  env.cfg.terminations = {
    "anchor_pos": MagicMock(params={"threshold": 0.31}),
    "anchor_ori": MagicMock(params={"threshold": 0.63}),
  }
  num_goals = 2 * NUM_JOINTS * NUM_GOAL_FRAMES + GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
  specs = resolve_task_specs(TasksCfg(), rep, num_goals)
  active = specs if velocity else specs[:1]
  t_env = TorchWorldModelEnv(dynamics, rep, env, active, history_length, 0.05)
  m_rep = MlxGenCoordRepresentation(rep)
  m_env = MlxWorldModelEnv(
    m_rep,
    Motion(motion),
    [VelocityTask(TasksCfg().velocity)] if velocity else [],
    history_length,
    TerminationCfg.from_env(env, 0.05),
    max_step_reward(env),
  )
  proprio = obs_mode == "proprio"
  dim = rep.proprio_obs_dim(NUM_JOINTS) if proprio else rep.rep_state_dim
  return WmSetup(rep, dynamics, t_env, m_rep, m_env, specs, dim)


def make_start(s: WmSetup, batch: int, seed: int = 11) -> dict[str, torch.Tensor]:
  """Start states near the reference, at frames that run into both clip ends."""
  gen = torch.Generator().manual_seed(seed)
  motion = s.env.motion
  times = torch.randint(0, motion.time_step_total - 1, (batch,), generator=gen)
  times[:2] = torch.tensor([33, 86])  # a few frames before each clip end
  ref = [
    motion.root_pos_w,
    motion.root_quat_w,
    motion.joint_pos,
    motion.root_lin_vel_w,
    motion.root_ang_vel_w,
    motion.joint_vel,
  ]
  state = torch.cat([r[times] for r in ref], -1)
  state = state + torch.randn(state.shape, generator=gen) * 0.05
  state[:, 3:7] /= state[:, 3:7].norm(dim=-1, keepdim=True)
  start = {
    "state": state,
    "prev_action": torch.randn(batch, NUM_JOINTS, generator=gen) * 0.3,
    "sim_ctx": torch.rand(batch, SIM_CTX_DIM, generator=gen),
    "motion_time": times,
  }
  h = s.m_env.history_length
  if h > 1:
    start["sensor_window"] = torch.randn(batch, h, s.sensor_dim, generator=gen)
    # Leading runs of padding of every length, the newest frame always real.
    pads = torch.arange(batch) % h
    start["pad_mask"] = torch.arange(h)[None] < pads[:, None]
  return start


def record_rand(monkeypatch) -> list[torch.Tensor]:
  """Make ``torch.rand_like`` keep what it draws, in call order."""
  draws: list[torch.Tensor] = []
  real = torch.rand_like

  def rand_like(*args, **kwargs):
    draws.append(real(*args, **kwargs))
    return draws[-1]

  monkeypatch.setattr(torch, "rand_like", rand_like)
  return draws


def replay_noise(s: WmSetup, draws: list[torch.Tensor], steps: int) -> list[dict]:
  """The recorded draws as the MLX env's noise dicts: one for ``reset``, then one
  per step, in the order the torch env makes them (goal, warm start, sensor)."""
  left = iter(draws)
  names = [f"goal_{t.name}" for t in s.m_env.tasks]
  sensor = ["sensor"] if s.m_env.proprio else []
  warm = ["warm"] if s.m_env.history_length > 1 else []
  out = [{n: to_mx(next(left)) for n in names + warm + sensor}]
  out += [{n: to_mx(next(left)) for n in names + sensor} for _ in range(steps)]
  assert next(left, None) is None, "torch drew more noise than the MLX env consumes"
  return out
