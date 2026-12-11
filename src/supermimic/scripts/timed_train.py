"""``train.py`` with per-update timing and metrics written to a JSONL file.

Added by Hongyi Hao, 2026, for the Apple Silicon port. Training is unchanged;
the script wraps a few methods with device-synchronized timers:

- ``SuperMimicRunner.step`` (one sim collection step) → ``collect`` records
- ``WorldModelLearner.update`` / ``BpttPolicyLearner.update`` → ``update`` records
  with seconds and the returned losses (``Loss/*``, ``Policy/*``)
- with ``--timing-muon``: every ``Muon.step`` (stock or fp32-NS), summed per
  update; this adds two syncs per optimizer step, so take headline timings from
  a run without it

Usage (the timing options come first, then the usual ``train.py`` arguments)::

  WANDB_MODE=offline python src/supermimic/scripts/timed_train.py \\
    --timing-out run.jsonl [--timing-muon] SuperMimic-GenCoord-G1 --device mps ...
"""

from __future__ import annotations

import json
import resource
import sys
import time
from collections.abc import Callable
from typing import Any

import torch


def _sync() -> None:
  if torch.backends.mps.is_available():
    torch.mps.synchronize()
  if torch.cuda.is_available():
    torch.cuda.synchronize()


def _scalars(logs: dict[str, Any]) -> dict[str, float]:
  out = {}
  for k, v in logs.items():
    if isinstance(v, torch.Tensor):
      out[k] = float(v.detach().float().cpu())
    elif isinstance(v, (int, float)):
      out[k] = float(v)
  return out


def main() -> None:
  argv = sys.argv[1:]
  if "--timing-out" not in argv:
    raise SystemExit("usage: timed_train.py --timing-out FILE [--timing-muon] TASK ...")
  i = argv.index("--timing-out")
  out_path = argv[i + 1]
  del argv[i : i + 2]
  time_muon = "--timing-muon" in argv
  if time_muon:
    argv.remove("--timing-muon")
  sys.argv = [sys.argv[0], *argv]

  # Imported after argv surgery; train's module-level imports do not parse args.
  from supermimic.learners.learner_utils import Fp32NsMuon
  from supermimic.learners.policy_learner import BpttPolicyLearner
  from supermimic.learners.wm_learner import WorldModelLearner
  from supermimic.runners.supermimic_runner import SuperMimicRunner
  from supermimic.scripts import train

  out = open(out_path, "w")  # noqa: SIM115 - closed at exit
  muon_seconds = [0.0]
  peak_mps = [0]
  has_mps = torch.backends.mps.is_available()
  counters = {"collect": 0, "wm": 0, "policy": 0}

  def emit(record: dict[str, Any]) -> None:
    out.write(json.dumps(record) + "\n")
    out.flush()

  def timed_update(kind: str, fn: Callable) -> Callable:
    def wrapper(self, *args, **kwargs):
      _sync()
      muon_seconds[0] = 0.0
      t0 = time.perf_counter()
      logs = fn(self, *args, **kwargs)
      _sync()
      dt = time.perf_counter() - t0
      if has_mps:
        peak_mps[0] = max(peak_mps[0], torch.mps.driver_allocated_memory())
      record = {"kind": kind, "n": counters[kind], "seconds": dt, **_scalars(logs)}
      if time_muon:
        record["muon_seconds"] = muon_seconds[0]
      counters[kind] += 1
      emit(record)
      return logs

    return wrapper

  def timed_step(fn: Callable) -> Callable:
    def wrapper(self, *args, **kwargs):
      t0 = time.perf_counter()
      result = fn(self, *args, **kwargs)
      _sync()
      emit(
        {
          "kind": "collect",
          "n": counters["collect"],
          "seconds": time.perf_counter() - t0,
        }
      )
      counters["collect"] += 1
      return result

    return wrapper

  def timed_muon(fn: Callable) -> Callable:
    def wrapper(self, *args, **kwargs):
      _sync()
      t0 = time.perf_counter()
      result = fn(self, *args, **kwargs)
      _sync()
      muon_seconds[0] += time.perf_counter() - t0
      return result

    return wrapper

  WorldModelLearner.update = timed_update("wm", WorldModelLearner.update)
  BpttPolicyLearner.update = timed_update("policy", BpttPolicyLearner.update)
  SuperMimicRunner.step = timed_step(SuperMimicRunner.step)
  if time_muon:
    torch.optim.Muon.step = timed_muon(torch.optim.Muon.step)
    Fp32NsMuon.step = timed_muon(Fp32NsMuon.step)

  t_start = time.perf_counter()
  try:
    train.main()
  finally:
    summary: dict[str, Any] = {
      "kind": "summary",
      "wall_seconds": time.perf_counter() - t_start,
      # macOS reports ru_maxrss in bytes.
      "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if has_mps:
      # Sampled after every update; torch has no MPS high-water mark.
      summary["mps_driver_allocated_bytes_peak"] = peak_mps[0]
    emit(summary)
    out.close()


if __name__ == "__main__":
  main()
