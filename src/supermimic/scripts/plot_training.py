"""Plot the training curves of one or more local runs, e.g. MLX against MPS.

Added by Hongyi Hao, 2026. Reads each run's ``metrics.jsonl``; works while the run
is still training. Needs matplotlib::

  python src/supermimic/scripts/plot_training.py logs/<task>/<timestamp> [more runs]
      [--out curves.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230", "#1f9d6b", "#b04fc4"]  # fixed order, one per run
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# (metrics.jsonl key, title, log scale)
PANELS = [
  ("Train/mean_episode_length", "Real episode length, steps (full: 500)", False),
  ("Train/mean_reward", "Real reward per episode (maximum: 50)", False),
  ("Loss/state", "World-model loss (lower is better)", True),
  ("Policy/reward", "Imagined reward (inside the world model)", False),
]


def load(log_dir: Path) -> tuple[str, list[dict]]:
  rows = [json.loads(x) for x in (log_dir / "metrics.jsonl").read_text().splitlines()]
  name = None
  config = log_dir / "run_config.json"
  if config.exists():
    name = json.loads(config.read_text())["runner_cfg"]["run_name"]
  return name or log_dir.name, rows


def smooth(values: list[float], window: int) -> list[float]:
  """Trailing mean, so the newest point is never extrapolated."""
  out = []
  for i in range(len(values)):
    chunk = values[max(0, i - window + 1) : i + 1]
    out.append(sum(chunk) / len(chunk))
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("log_dirs", nargs="+", type=Path)
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args()
  if len(args.log_dirs) > len(COLORS):
    parser.error(f"at most {len(COLORS)} runs per plot")

  colors = {"text.color": TEXT, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2}
  ticks = {"xtick.color": TEXT2, "ytick.color": TEXT2}
  plt.rcParams.update({"font.size": 9} | colors | ticks)
  runs = [load(d) for d in args.log_dirs]
  fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
  for ax, (key, title, log) in zip(axes.flat, PANELS, strict=True):
    for (name, rows), color in zip(runs, COLORS, strict=False):
      points = [(r["seconds"] / 60, r[key]) for r in rows if key in r]
      if not points:
        continue
      x, y = zip(*points, strict=True)
      ax.plot(x, y, color=color, lw=1, alpha=0.25)
      ax.plot(x, smooth(list(y), max(1, len(y) // 30)), color=color, lw=2, label=name)
    ax.set_title(title, loc="left", fontsize=10)
    if log:
      ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
  for ax in axes[1]:
    ax.set_xlabel("Training time (minutes)")
  if len(runs) > 1:
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=4, frameon=False)
  out = args.out or args.log_dirs[0] / "curves.png"
  fig.savefig(out, dpi=150)
  print(f"Saved to {out}")


if __name__ == "__main__":
  main()
