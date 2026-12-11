"""Measure how well a local run's policy tracks the motion, in the simulator.

Added by Hongyi Hao, 2026. Starts many robots at random frames of the motion, lets
the policy drive each for ``--seconds`` and reports how many stay up and how
closely they follow. Works on checkpoints from any backend::

  python src/supermimic/scripts/evaluate.py --log-dir logs/<task>/<timestamp>

A robot fails when training would end its episode (pelvis height or tilt too far
from the reference). Errors count only the time before a failure, so read them
next to the success rate. The numbers also go to ``eval.json`` in the log dir.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mjlab
import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.local_run import load_run_config
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td


@dataclass
class EvalConfig:
  log_dir: str
  """The run's log directory, e.g. logs/SuperMimic-GenCoord-G1/<timestamp>."""
  num_envs: int = 128
  seconds: float = 10.0
  """Length of each attempt (training episodes are 10 s)."""
  seed: int = 0
  motion_file: str | None = None
  """Evaluate on another motion than the one the run was trained on."""
  device: str = "cpu"


def evaluate(cfg: EvalConfig) -> dict[str, float]:
  configure_torch_backends()
  log_dir = Path(cfg.log_dir)
  run_config = load_run_config(log_dir)
  runner_cfg = load_runner_cfg(run_config)

  env_cfg = load_env_cfg(run_config["task_id"], play=True)
  env_cfg.seed = cfg.seed
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.episode_length_s = cfg.seconds
  motion_cfg = env_cfg.commands["motion"]
  motion_cfg.motion_file = cfg.motion_file or run_config["motion_file"]
  motion_cfg.sampling_mode = "uniform"  # every attempt at a random frame
  motion_cfg.joint_position_range = (0.0, 0.0)  # starting on the reference
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device))

  wm = build_world_model(runner_cfg, env, cfg.device)
  actor = build_actor(runner_cfg, wm, cfg.device)
  actor.load_state_dict(torch.load(log_dir / "actor.pt", map_location=cfg.device))
  actor.set_slot_mix({"motion": 1.0})
  actor.eval()
  result = _rollout(env, wm, actor, runner_cfg.actor_obs == "proprio")
  env.close()
  return result


@torch.no_grad()
def _rollout(env, wm, actor, proprio: bool) -> dict[str, float]:
  rep, n = wm.representation, env.num_envs
  base = env.unwrapped
  motion = base.command_manager.get_term("motion")
  sim_ctx = wm.sim_context.read(base)
  max_reward = base.step_dt * sum(
    term.weight for term in env.cfg.rewards.values() if term.weight > 0
  )

  alive = torch.ones(n, dtype=torch.bool, device=base.device)
  failed = torch.zeros_like(alive)
  steps = torch.zeros(n, device=base.device)
  names = ("error_body_pos", "error_body_rot", "error_anchor_pos", "error_joint_pos")
  sums = dict.fromkeys((*names, "reward"), 0.0)
  scored = 0

  obs, _ = env.reset()
  history = None
  while alive.any():
    sensor = rep.compute_actor_sensor(
      rep.represent(obs["full_state"]),
      sim_ctx,
      sim_actor_obs=obs["actor"] if proprio else None,
    )
    if history is None:
      history = sensor[:, None].repeat(1, actor.history_length, 1)
    else:
      history = torch.cat([history[:, 1:], sensor[:, None]], dim=1)
    goal = {"motion": extract_actor_goal(obs["goal"])}
    obs, reward, dones, _ = env.step(actor(build_actor_obs_td(goal, history)))

    steps += alive
    sums["reward"] += reward[alive].sum().item()
    done = dones.bool()
    # An attempt ends with its first reset; only a fall is a failure.
    failed |= alive & base.termination_manager.terminated
    alive &= ~done
    # A reset env's metrics already describe its next attempt.
    for name in names:
      sums[name] += motion.metrics[name][alive].sum().item()
    scored += int(alive.sum())

  total = steps.sum().item()
  scored = max(scored, 1)
  num_joints = motion.joint_pos.shape[-1]
  return {
    "success_rate": 1.0 - failed.float().mean().item(),
    "mean_seconds_before_end": steps.mean().item() * base.step_dt,
    "reward_fraction_of_max": sums["reward"] / total / max_reward,
    "body_pos_error_m": sums["error_body_pos"] / scored,
    "body_rot_error_rad": sums["error_body_rot"] / scored,
    "root_pos_error_m": sums["error_anchor_pos"] / scored,
    # mjlab reports the norm over the joints; this is per joint.
    "joint_pos_rms_error_rad": sums["error_joint_pos"] / scored / num_joints**0.5,
  }


def main() -> None:
  cfg = tyro.cli(EvalConfig, config=mjlab.TYRO_FLAGS)
  result = evaluate(cfg)
  out = Path(cfg.log_dir) / "eval.json"
  out.write_text(json.dumps(result, indent=2))
  print(f"\n{cfg.num_envs} attempts of up to {cfg.seconds:g} s, {cfg.log_dir}")
  for name, value in result.items():
    print(f"  {name:26s} {value:.3f}")
  print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
  main()
