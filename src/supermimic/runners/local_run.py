"""A run's local record: its config, saved next to its checkpoints.

Added by Hongyi Hao, 2026, so that a run trained offline (``WANDB_MODE=offline``)
can be played back and evaluated from its log directory. Upstream reads the
config from the W&B server. ``train.py --resume`` reads it too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RUN_CONFIG = "run_config.json"


def save_run_config(
  log_dir: Path,
  task_id: str,
  runner_cfg: dict[str, Any],
  motion_file: str | list[str],
  **settings: Any,
) -> None:
  """``settings`` are more of train.py's options, saved under their own names."""
  config = {"task_id": task_id, "motion_file": motion_file, **settings}
  config["runner_cfg"] = runner_cfg
  (log_dir / RUN_CONFIG).write_text(json.dumps(config, indent=2))


def load_run_config(log_dir: Path) -> dict[str, Any]:
  path = log_dir / RUN_CONFIG
  if not path.exists():
    raise FileNotFoundError(
      f"{path} not found: pass a run's log directory (runs made before this file "
      "was added cannot be reloaded)"
    )
  return json.loads(path.read_text())
