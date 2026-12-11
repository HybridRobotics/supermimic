# Modified by Hongyi Hao, 2026: --sim-device builds the env on its own device (default: --device); --runner.backend mlx trains with MLX; --resume continues a run.
"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.local_run import load_run_config
from supermimic.runners.resume import RESUME_FILE
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  setup_device,
)


@dataclass
class ResumeConfig:
  resume: str | None = None
  """Continue the run in this log directory, e.g. logs/<task>/<timestamp>. The run's
  settings become the defaults, except its ``--env`` options (only the seed is
  kept): repeat those."""


@dataclass(kw_only=True)
class TrainConfig(ResumeConfig):
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  sim_device: str | None = None
  """Device for the mjlab env (default: ``device``). E.g. ``--sim-device cpu
  --device mps`` simulates on the CPU and trains on the Apple GPU."""
  registry_name: str | None = "supermimic/wandb-registry-motions/lafan_run1_subject5"
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=SuperMimicRunnerCfg(),
    )

  @staticmethod
  def from_run(task_id: str, log_dir: str) -> "TrainConfig":
    """The settings of the run saved in ``log_dir``."""
    if not (Path(log_dir) / RESUME_FILE).exists():
      raise SystemExit(
        f"[ERROR] {log_dir} has no {RESUME_FILE}: it is not a run's log directory, "
        "or the run was made before resuming was added"
      )
    saved = load_run_config(Path(log_dir))
    if saved["task_id"] != task_id:
      raise SystemExit(f"[ERROR] {log_dir} is a run of {saved['task_id']}")
    cfg = TrainConfig.from_task(task_id)
    cfg.runner = load_runner_cfg(saved)
    cfg.runner.wandb_run_path = None  # the run's own weights replace its warm start
    cfg.env.seed = saved["seed"]
    for name in ("num_envs", "device", "sim_device"):
      setattr(cfg, name, saved[name])
    motion = saved["motion_file"]
    cfg.motion_file = motion if isinstance(motion, str) else ",".join(motion)
    return cfg


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  # A resumed run's settings have to be known before the options are parsed.
  resume = tyro.cli(
    ResumeConfig,
    args=remaining_args,
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )[0].resume
  if resume is None:
    default = TrainConfig.from_task(chosen_task)
  else:
    default = TrainConfig.from_run(chosen_task, resume)
  args = tyro.cli(
    TrainConfig, args=remaining_args, default=default, config=mjlab.TYRO_FLAGS
  )

  runner_cls = SuperMimicRunner
  if args.runner.backend == "mlx":
    if args.device not in (None, "cpu") or args.sim_device not in (None, "cpu"):
      raise SystemExit("--runner.backend mlx runs torch on the CPU: drop --device")
    # Optional dependency, Apple silicon only.
    from supermimic.mlx.runner import MlxSuperMimicRunner

    args.device, runner_cls = "cpu", MlxSuperMimicRunner

  device = setup_device(args.device)
  sim_device = args.sim_device or device
  if sim_device != device:
    print(f"[INFO] Simulating on {sim_device}, learning on {device}")
  print(f"[INFO] Loading environment: {chosen_task}")

  if args.motion_file:
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None  # avoid linking a stale registry artifact for lineage
    print(f"[INFO] Using local motion file: {args.motion_file}")
  else:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )

  env = create_env(args.env, args.num_envs, sim_device)

  # Init Runner
  runner = runner_cls(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
    sim_device=sim_device,
  )

  runner.run(None if args.resume is None else Path(args.resume))


if __name__ == "__main__":
  main()
