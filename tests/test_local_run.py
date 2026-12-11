"""A run's locally saved config, and the metrics file next to it."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

import supermimic.utils.logger as logger_module
from supermimic.runners.local_run import load_run_config, save_run_config
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.utils.logger import Logger


def test_saved_config_rebuilds_the_runner_cfg(tmp_path):
  cfg = SuperMimicRunnerCfg(actor_hidden_dims=(8, 4), run_name="x", backend="mlx")
  save_run_config(tmp_path, "SuperMimic-GenCoord-G1", asdict(cfg), "motion.npz")
  loaded = load_run_config(tmp_path)
  assert load_runner_cfg(loaded) == cfg
  assert loaded["task_id"] == "SuperMimic-GenCoord-G1"
  assert loaded["motion_file"] == "motion.npz"


def test_missing_config_is_explained(tmp_path):
  with pytest.raises(FileNotFoundError, match="log directory"):
    load_run_config(tmp_path)


def test_metrics_file(tmp_path, monkeypatch):
  rows = []
  monkeypatch.setattr(logger_module.wandb, "log", lambda row, step: rows.append(row))
  logger = Logger("run", num_envs=2, max_episode_length=10, device="cpu")
  times = dict(collect_time=1.0, wm_learn_time=1.0, policy_learn_time=2.0)
  logger.log(0, 2, loss_dict={}, num_collected_steps=4, **times)  # no path yet
  logger.metrics_path = tmp_path / "metrics.jsonl"
  for it in (1, 2):
    logger.log(it, 2, loss_dict={"Loss/state": 0.5}, num_collected_steps=4, **times)
  saved = [json.loads(x) for x in logger.metrics_path.read_text().splitlines()]
  assert [r["it"] for r in saved] == [1, 2]
  assert [r["sim_steps"] for r in saved] == [8, 12]
  assert [r["seconds"] for r in saved] == [8.0, 12.0]
  assert saved[0].items() >= rows[1].items()  # W&B's row, plus the counters
