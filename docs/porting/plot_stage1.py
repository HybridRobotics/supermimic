"""Stage 1 figure: CPU vs MPS learner curves (same seed and config).
Usage: python docs/porting/plot_stage1.py  (reads docs/porting/data/stage1/*.jsonl)"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA = HERE / "data" / "stage1"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1, 2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def series(name, kind, key):
  recs = [json.loads(line) for line in open(DATA / f"{name}.jsonl")]
  return [r[key] for r in recs if r["kind"] == kind and key in r]


rows = [
  ("bf16", "cpu_rr128_cold", "mps_rr128_cold"),
  ("fp32", "cpu_rr128_fp32", "mps_rr128_fp32"),
]
cols = [
  ("wm", "Loss/state", "World-model loss (state)", True),
  ("policy", "Policy/reward", "Imagined reward (per s)", False),
]

plt.rcParams.update(
  {
    "font.size": 9,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "text.color": TEXT,
  }
)
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
for i, (ns, cpu, mps) in enumerate(rows):
  for j, (kind, key, title, logy) in enumerate(cols):
    ax = axes[i][j]
    for name, color, style, label in [
      (cpu, BLUE, "-", "CPU"),
      (mps, ORANGE, "--", "MPS"),
    ]:
      y = series(name, kind, key)
      assert all(math.isfinite(v) for v in y), name
      ax.plot(range(1, len(y) + 1), y, color=color, lw=2, ls=style, label=label)
      ax.annotate(
        label,
        (len(y), y[-1]),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        color=TEXT,
        fontsize=8,
      )
    if logy:
      ax.set_yscale("log")
    ax.set_title(f"{title} · Muon NS {ns}", loc="left", fontsize=10, color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
      ax.spines[s].set_visible(False)
    ax.set_xlim(0, 47)
    if i == 1:
      ax.set_xlabel("update #")
axes[0][0].legend(frameon=False, loc="upper right")
fig.suptitle(
  "Stage 1 · same seed (1) and config, 32 envs, replay-ratio 128 · learners on CPU vs MPS (sim on CPU)",
  x=0.01,
  ha="left",
  fontsize=10,
  color=TEXT,
)
fig.tight_layout()
fig.savefig(HERE / "stage1_cpu_vs_mps.png", dpi=150)
print("wrote", HERE / "stage1_cpu_vs_mps.png")
