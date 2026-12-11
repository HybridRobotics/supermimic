# Porting notes: SuperMimic on Apple Silicon (PyTorch CPU/MPS → MLX)

Running log of the macOS port. Newest stage last.

## Environment

| Item | Value |
|---|---|
| Machine | Apple M5 Pro, 18 cores, 48 GB unified memory, macOS (Darwin 27.2) |
| Python | 3.13.18 (conda env `supermimic`) |
| torch | 2.15.0 (MPS available); `torch.get_num_threads()` = 6 |
| mjlab | 1.6.0 (editable, `../mjlab_research`, unmodified) |
| mujoco / mujoco-warp / warp-lang | 4.0.1 / 4.0.1 / 1.20.0 |
| rsl-rl-lib / tensordict / tyro | 5.5.2 / 0.15.6 / 1.0.17 |
| mlx | 0.32.5 (installed in Stage 2 with `pip install mlx==0.32.5`) |

Env setup done in this port: `pip install "pytest>=9.0.2"` (it is in the repo's `dev`
dependency group but was missing from the conda env).

## Stage 0: original code on CPU

**Result: runs on macOS CPU with no source changes.** `torch.compile` (Inductor CPU
backend), fused/capturable Adam and `torch.optim.Muon` all work on CPU in torch 2.15.
`CapturedUpdate` already falls back to eager off CUDA, and bf16 autocast is already
gated on `is_cuda`.

### CLI note: tuple flags use Python syntax

mjlab's `TYRO_FLAGS` includes `UsePythonSyntaxForLiteralCollections`, so tuple flags
take **one** Python-literal token. `--runner.dynamics-hidden-dims 512 512` fails with
`Unrecognized options: 512, 256`; write `"(512, 512)"` instead. The working command:

```bash
WANDB_MODE=offline python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --device cpu --num-envs 32 \
  --motion-file ~/Desktop/Projects/motions/npz/run1_subject5.npz \
  --runner.dynamics-hidden-dims "(512, 512)" --runner.actor-hidden-dims "(512, 256)" \
  --runner.wm.batch-size 256 --runner.wm.num-batches 2 \
  --runner.policy.batch-size 256 --runner.policy.horizon 16 \
  --runner.replay-ratio 4 --runner.max-iterations 50 \
  --runner.run-name mac_cpu_smoke
```

### Smoke run (the command above)

Exit 0, 50 iterations, 42.4 s wall for the whole process (including startup).
WM loss and policy reward are logged.

| Log window (10 iters) | Collection | WM learn | Policy learn |
|---|---|---|---|
| 0 | 5.47 s (first steps: Warp kernel load, env warm-up) | – | – |
| 1 | 0.42 s | – | – |
| 2 | 0.15 s | – | – |
| 3 | 0.15 s | – | – |
| 4 | 0.15 s | 14.44 s | 4.88 s |

Final logged values: `Loss/state` 6.29, `Policy/reward` −0.29, `Policy/value_function`
0.061, mean episode length 24.3.

**Caveat: this config trains only once in 50 iterations.** The runner's train ratio is
`num_envs / wm.num_batches / wm.batch_size / wm.horizon * replay_ratio`
= 32 / 2 / 256 / 8 × 4 = 1/32, so there is one WM + policy update every 32 sim steps
(here at step 32). That one update's 14.4 s + 4.9 s is mostly a **cold
`torch.compile`** (later runs reuse Inductor's on-disk cache). So this run measures
compile cost, not per-update training cost.

### Steady-state timing run (`--runner.replay-ratio 128`, otherwise identical)

Ratio = 1, so about one update per sim step. Exit 0, 108 s wall.

| Log window | Collection | WM learn | Policy learn | `Loss/state` | `Policy/reward` |
|---|---|---|---|---|---|
| 1 (first updates) | 0.39 s | 6.48 s | 3.67 s | 7.61 | −0.55 |
| 2 | 0.16 s | 14.74 s | 8.47 s | 2.63 | 0.11 |
| 3 | 0.16 s | 14.88 s | 8.51 s | 1.55 | 0.32 |
| 4 | 0.16 s | 14.97 s | 8.53 s | 1.23 | 0.50 |

Steady state on CPU (32 envs, the small MLPs):

- **Collection: ≈ 16 ms per sim iteration**
- **WM update: ≈ 1.49 s** (2 batches × 256 × horizon 8)
- **Policy update: ≈ 0.85 s** (BPTT horizon 16, batch 256, plus the critic fit)
- Amortized in the smoke config (1 update / 32 iters): ≈ 16 ms + 2.34 s / 32 ≈ **89 ms/iter**,
  of which about 82% is training.

WM loss falls and imagined reward rises across windows, so the learning loop works.

### Where CPU training time goes (cProfile, 30 iters, replay-ratio 128)

| Function | Cumulative |
|---|---|
| `_optimize_step` (all learners) | 47.5 s |
| ↳ `torch.optim.Muon.step` | 42.4 s |
| ↳ `_zeropower_via_newtonschulz` (552 calls, 75 ms each) | 41.5 s |
| `torch.addmm` (tottime, almost all inside Newton–Schulz) | 41.9 s |
| `_fit_critic` | 4.7 s |
| autograd backward | 4.8 s |

**Muon accounts for about 80% of CPU training time.** `torch.optim.Muon` always
casts the gradient to **bfloat16** for Newton–Schulz (`grad.to(dtype=torch.bfloat16)`).
On this CPU a bf16 512³ `addmm` takes 1.16 ms against 0.24 ms in fp32 (isolated
microbenchmark), and it is slower again inside the training loop. Not changed in
Stage 0 because it is a speed problem, not a blocker.

This also matters later:
- Stage 1 (MPS): bf16 matmul runs natively on the GPU, so this cost should mostly go away.
- Stage 2 (MLX parity): torch's Muon update is only bf16-accurate, so the MLX
  optimizer-step parity test cannot hit 1e-5 against `torch.optim.Muon` as is. It
  needs either an fp32 reference Newton–Schulz or a bf16-level tolerance with a
  written justification.

### Tests

`WANDB_MODE=offline python -m pytest -q tests/` → **205 passed**, 0 failed (3.0 s).

### Other observations

- MuJoCo Warp prints `linesearch iterations limit reached - please increase
  ls_iterations beyond 20` (12 times in the smoke run). It comes from the solver
  when the untrained policy produces violent contacts. This is upstream behavior and
  harmless here.
- `torch.jit.script` deprecation and opentelemetry warnings come from dependencies.
- `logs/` and `wandb/` outputs are gitignored, so runs leave the tree clean.
- `cProfile` cannot run `train.py` as `__main__`: tyro fails to resolve postponed
  annotations (`NameError: ManagerBasedRlEnvCfg`). Profile through a driver that
  imports `supermimic.scripts.train.main` instead.

## Stage 1: simulation on CPU, learners on MPS

**Result: works.** `--sim-device cpu --device mps` runs the 50-iteration smoke config
and the timing config with WM loss and imagined reward logged, no NaN/Inf. Training per
update is **3.9× faster** than the Stage 0 CPU baseline (574 ms vs 2243 ms, steady
state). Every change is a no-op when `sim_device == device`, so single-device runs
(the CUDA path included) are unchanged. Tests: **228 passed** (205 upstream + 23 new).

### What changed and why

| File | Change | Why |
|---|---|---|
| `device_bridge.py` (new) | `on_device(obj, device)`: the object itself if its tensors are already on `device`, else a cached shallow copy with tensor attributes (and nested ones, e.g. `motion.fk`) moved | The reference motion and its FK tables are owned by mjlab on the sim device but read by the learners every step. Read-only snapshot; mjlab is not modified |
| `scripts/train.py` | `--sim-device` (default: `--device`); env built there, runner told both | The split itself |
| `runners/supermimic_runner.py` | `sim_device`; actions → sim, `prev_action`/motion times/`time_outs`/`dones` → learners; learner-device motion view; logger and `ReturnSampler` on the sim device; `SimContext` on the learner device; `muon_ns_fp32` cfg field | The sim↔learner boundary. The sampler reads only sim outputs, steers the sim's motion command and keeps a **float64** accumulator, which MPS lacks |
| `sim_context.py` | `read()` moves the raw sim values to the module's device before normalizing | `SimContext` lives with the learners (also used by `denormalize` on learner tensors) |
| `representations.py` | `bind()` moves the soft joint limits and (GenCoord) the FK tables to the representation's device | Used in the WM reward on learner tensors |
| `envs/world_model_env.py` | optional `device` kwarg puts the reference motion on the learner device (`None` = as before) | Goals/termination/reward lookups in imagination |
| `learners/learner_utils.py` | `newton_schulz(..., dtype)`, `Fp32NsMuon`, `build_optimizers(muon_ns_fp32=False)`; `CapturedUpdate`'s eager path calls `torch.mps.synchronize()` on MPS | Opt-in fp32 Muon (below). The sync mirrors the CUDA path (which syncs after each replay); without it queued GPU work leaks out of the runner's WM/policy timers |
| `learners/wm_learner.py` | `muon_ns_fp32` passthrough; **no `torch.compile` on MPS** | Inductor's Metal backend generates a kernel with more buffer arguments than Metal allows for the MaxCoord rollout's backward (`no 'buffer' resource location available for 'in_ptr19'`). GenCoord compiles but the gain is small (below) |
| `learners/policy_learner.py` | `muon_ns_fp32` passthrough | |
| `scripts/timed_train.py` (new) | `train.py` + per-update device-synced timers → JSONL | Timing methodology below |
| `tests/test_device_split.py`, `tests/test_muon_fp32.py` (new) | 23 tests | Below |

Every modified upstream file carries a `# Modified by Hongyi Hao, 2026: ...` first line.

### Commands

Smoke config (quoted tuple flags, see Stage 0), learners on MPS:

```bash
WANDB_MODE=offline python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --sim-device cpu --device mps --env.seed 1 --num-envs 32 \
  --motion-file ~/Desktop/Projects/motions/npz/run1_subject5.npz \
  --runner.dynamics-hidden-dims "(512, 512)" --runner.actor-hidden-dims "(512, 256)" \
  --runner.wm.batch-size 256 --runner.wm.num-batches 2 \
  --runner.policy.batch-size 256 --runner.policy.horizon 16 \
  --runner.replay-ratio 4 --runner.max-iterations 50 \
  --runner.run-name mac_mps_smoke
```

Timing runs: the same with `src/supermimic/scripts/timed_train.py --timing-out <file>.jsonl
[--timing-muon]` in place of `train.py`, `--runner.replay-ratio 128` (≈ one update per
sim step, 43 updates in 50 iterations), and `--device cpu` (no `--sim-device`) for the
CPU baseline. fp32 Newton–Schulz: add `--runner.muon-ns-fp32 True`. "Cold" runs set
`TORCHINDUCTOR_CACHE_DIR` to a fresh directory; "warm" runs reuse a populated one.

### Timing methodology

- `timed_train.py` wraps `SuperMimicRunner.step` (collection), `WorldModelLearner.update`
  and `BpttPolicyLearner.update`, synchronizing the device before stopping each timer.
  `--timing-muon` additionally times every `Muon.step` with syncs around it; those
  runs are used only for the Muon split.
- **First** = the first update (includes `torch.compile` and/or MPS kernel warm-up).
  **Steady** = mean over updates 2–43. In every run the second update is already at
  the steady level (sd ≤ 1% for WM), so nothing else is excluded.
- Seed `--env.seed 1` for all runs. mjlab's `seed_rng` seeds torch globally (MPS
  included); networks are initialized on CPU and moved, so both backends start from
  the same weights.
- Runs execute one at a time (the sim shares the CPU with CPU learners).
- Raw per-update records: `docs/porting/data/stage1/*.jsonl`.

### Timing: CPU (Stage 0 baseline) vs MPS, same config and seed

Replay-ratio-128 timing config, torch's stock (bf16) Muon:

| | CPU learners | MPS learners | speed-up |
|---|---|---|---|
| WM update, first (cold Inductor cache) | 13.93 s | 0.08 s | |
| WM update, first (warm cache) | 2.15 s | 0.08 s | |
| **WM update, steady** | **1426 ms** | **37.7 ms** | 37.8× |
| Policy update, first (cold) | 4.69 s | 3.49 s | |
| Policy update, first (warm) | 1.18 s | 1.02 s | |
| **Policy update, steady** | **817 ms** | **536 ms** | 1.5× |
| **Training per update, steady** | **2243 ms** | **574 ms** | **3.9×** |
| Collection, first step | 3.54 s | 0.73 s | |
| Collection, steady (per sim step, 32 envs) | 17.4 ms | 20.4 ms | 0.85× |
| Whole process (50 iters, cold) | 117.9 s | 30.3 s | |
| Peak RSS / MPS driver memory | 1.73 GiB / – | 1.45 GiB / 1.31 GiB | |

Smoke config (replay ratio 4: one update in 50 iterations, so first-update only):

| | CPU | MPS |
|---|---|---|
| WM update (first = only, cold) | 13.85 s | 0.08 s |
| Policy update (first = only, cold) | 4.66 s | 3.08 s |
| Collection steady | 16.6 ms | 20.2 ms |
| Whole process | 23.6 s | 5.7 s |
| Steady-state cost per sim iteration, amortized (collection + 1/32 of an update, from the table above) | 87.5 ms | 38.3 ms |

Notes on the numbers:
- On MPS the WM learner runs eagerly (see the change table). With `torch.compile` the
  steady WM update was 14.1 ms instead of 37.7 ms, at the price of a 10.7 s cold first
  update (and it fails outright for MaxCoord). Data: `mps_compiledwm_*.jsonl`.
- The first *policy* update on MPS is 3.5 s cold vs 1.0 s warm although the policy
  learner does not compile on MPS; something on its path (likely an mjlab helper)
  still goes through Inductor's cache.
- Collection is 3 ms/step slower with MPS learners: the actor runs on the GPU for 32
  envs and actions are copied back to the CPU sim every step.

### Where the MPS time goes

cProfile of the MPS timing run (43 policy updates ≈ 23 s): ~9.6 s blocked in
`torch.mps.synchronize` (queued GPU work), 6.8 s in autograd's backward dispatch through
the 16-step BPTT graph, ~5 s in mjlab's `ForwardKinematics` (a Python loop of tiny ops,
called from the WM reward), 1 s in the critic fit. So the policy update is bound by
**per-op dispatch/launch overhead**, not GPU math or Muon. On CUDA the runner
`torch.compile`s `wm_env.step` and the actor; that is gated to CUDA and was left alone.

### Muon breakdown

Seconds spent in `Muon.step` per update (from the `--timing-muon` runs), steady state:

| | WM update | of which Muon | Policy update (actor + 20 critic steps) | of which Muon |
|---|---|---|---|---|
| CPU, stock bf16 NS | 1459 ms | **1433 ms (98%)** | 834 ms | **390 ms (47%)** |
| CPU, fp32 NS | 34.6 ms | 9.5 ms (27%) | 448 ms | 7.5 ms (2%) |
| MPS, stock bf16 NS | 38.4 ms | 1.6 ms (4%) | 528 ms | 11.6 ms (2%) |
| MPS, fp32 NS | 40.8 ms | 2.8 ms (7%) | 545 ms | 12.4 ms (2%) |

Headline (no Muon timers) fp32-NS runs: CPU 34.7 ms WM + 450 ms policy; MPS 38.7 ms +
536 ms. So on MPS Muon is ~2% of training time and fp32 NS costs ~1 ms per WM update;
on CPU fp32 NS removes nearly all of Muon's cost.

**Why bf16 is so slow on CPU:** on this arm64 CPU, a bf16 matmul whose right operand is
not transposed takes a slow path: `a @ a.T` 1.09 ms vs `a @ a` 67 ms (512×512),
single-threaded speed either way. Newton–Schulz does 10 such products per call
(`gram @ gram`, `gram_update @ ortho`), so one 512×512 orthogonalization costs ~700 ms
in bf16 vs 4.8 ms in fp32.

**Consequence:** with fp32 NS, CPU learners (485 ms/update) are *faster* than MPS
learners (574 ms/update) at this small config; MPS wins only on the world-model part.
The MPS advantage should grow with batch and network size (Stage 3 will check).

**The opt-in flag:** `--runner.muon-ns-fp32 True` (default `False` → `torch.optim.Muon`
unchanged). `Fp32NsMuon` subclasses `torch.optim.Muon` and re-implements its single-
tensor update (Nesterov momentum via `lerp`, decoupled weight decay 0.1, `match_rms_adamw`
lr scaling) around a Newton–Schulz with a configurable dtype. In bf16 mode it is
bit-identical to `torch.optim.Muon` on CPU and MPS (tested), which is what makes the
fp32 mode a trustworthy parity reference for Stage 2.

### Numerics: CPU vs MPS curves

![CPU vs MPS learner curves](docs/porting/stage1_cpu_vs_mps.png)

(`python docs/porting/plot_stage1.py` regenerates it from the JSONL data.)

| Muon NS | metric | update 1 CPU / MPS | update 10 | update 20 | update 30 | mean of last 10 | Pearson r |
|---|---|---|---|---|---|---|---|
| bf16 | WM loss (state) | 10.41 / 10.66 | 4.00 / 4.05 | 2.07 / 2.26 | 1.56 / 1.61 | 1.24 / 1.17 | 0.999 |
| bf16 | imagined reward | 0.119 / 0.081 | −0.070 / −0.091 | 0.273 / 0.256 | 0.342 / 0.339 | 0.467 / 0.546 | 0.981 |
| fp32 | WM loss (state) | 10.41 / 10.66 | 4.00 / 4.05 | 2.07 / 2.26 | 1.56 / 1.60 | 1.24 / 1.17 | 0.999 |
| fp32 | imagined reward | 0.119 / 0.081 | −0.069 / −0.090 | 0.269 / 0.258 | 0.336 / 0.347 | 0.472 / 0.561 | 0.982 |

- **Same trend, no divergence, no NaN/Inf** in any record of any run (checked for every
  logged scalar). Value-function loss and grad norm also track (r = 0.95 and 0.87).
- The curves differ from update 1 because the two runs do not see the same data: replay
  sampling (`torch.randint(device=...)`) draws from the MPS generator, a different
  stream from the CPU one, and the sim trajectories drift apart once actions differ by
  float round-off. Bitwise agreement is therefore not expected here; Stage 2's parity
  tests will use identical inputs instead.
- Each device is **bit-for-bit deterministic** with a fixed seed: cold vs warm cache,
  and runs with vs without the timing hooks, give identical curves.
- bf16 vs fp32 Newton–Schulz gives near-identical training curves in this run.

### Other paths checked on split devices

- `SuperMimic-MaxCoord-G1` (AnalyticIK, its own `bind`): 30 iterations, trains (this is
  what exposed the Inductor/Metal failure).
- GenCoord with `--runner.actor-obs proprio --runner.history-length 3` (sim history
  ring, step-0 checkpoint + ONNX export): 20 iterations, trains.

### Tests added

- `tests/test_device_split.py` (13 tests): `same_device`; `on_device` is the identity on
  the same device, moves nested tensors (motion → `fk`) on another, caches, leaves the
  original untouched; `SimContext.read` lands on its module's device; `WorldModelEnv`
  keeps the sim's motion without/with the same device and puts it on the learner
  device otherwise. The `meta` device stands in for "another device" so these run
  anywhere; two more run only on MPS against real `mps` tensors.
- `tests/test_muon_fp32.py` (10 tests): bf16 `newton_schulz` equals torch's exactly;
  fp32 NS is within 5% (relative Frobenius) of bf16 with singular values in Muon's
  band; `Fp32NsMuon(ns_dtype=bf16)` matches `torch.optim.Muon` bit-for-bit over 3 steps
  on CPU and MPS; `build_optimizers` keeps the stock Muon by default.
- An end-to-end runner test with a real mjlab env was not added: building the env and
  compiling takes tens of seconds, against a 2 s suite. The smoke/timing runs above
  cover that path.

### Known limitations

- The learner-device motion view and soft joint limits are snapshots taken at startup.
  That is correct for the current tasks (both are static); a task that rewrote them
  during training would need a refresh.
- `play.py` and `benchmark.py` still take a single device (not run in this stage).

## Stage 2: the learning stack on MLX

Branch `mlx-port`. **Result: `--runner.backend mlx` trains the gencoord task, and every
parity check meets 1e-5 relative error, on MLX's CPU and GPU devices.** MaxCoord is
refused with an error (a later phase). Training quality and speed are Stage 3.

```bash
WANDB_MODE=offline python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --runner.backend mlx --env.seed 1 --num-envs 32 \
  --motion-file ~/Desktop/Projects/motions/npz/run1_subject5.npz \
  --runner.dynamics-hidden-dims "(512, 512)" --runner.actor-hidden-dims "(512, 256)" \
  --runner.wm.batch-size 256 --runner.wm.num-batches 2 \
  --runner.policy.batch-size 256 --runner.policy.horizon 16 \
  --runner.replay-ratio 4 --runner.max-iterations 50 \
  --runner.run-name mac_mlx_smoke
```

Do not pass `--device`: torch stays on the CPU and MLX picks the GPU.

### Layout (`src/supermimic/mlx/`)

| File | Mirrors |
|---|---|
| `bridge.py` | the torch CPU ↔ numpy ↔ `mx.array` boundary, for tensors and module state |
| `math.py`, `fk.py` | the mjlab/supermimic quaternion helpers and forward kinematics in use |
| `models.py` | MLP, `EmpiricalNormalization`, `Dynamics`, `MultiEncoderAE` |
| `representation.py`, `motion.py` | `GenCoordRepresentation`, tracking reward, reference motion |
| `world_model_env.py` | `WorldModelEnv` |
| `optim.py`, `learners.py` | Adam + Muon + clipping; WM, BPTT and actor-critic learners |
| `replay_buffer.py` | `ReplayBuffer`, `sample_start` |
| `runner.py` | a `SuperMimicRunner` subclass: sim tensors in, actions out |

Parameters are flat dicts keyed like the torch `state_dict`. The torch modules are still
built first, so one seed gives the same initial weights on both backends, and MLX weights
are copied back into them before each checkpoint: `play.py` and the ONNX export need no
change. Random draws are made outside the compiled functions and passed in, which is what
lets the tests give both backends the same draws.

Upstream files changed: `supermimic_runner.py` (the `backend` option; existing code moved
into `_init_wm_training`, `_init_policy_learner`, `_record_env_step`, `_sample_start`, plus
an empty `_sync_checkpoint_modules`) and `train.py` (picks the runner). mlx is imported only
for `--runner.backend mlx`; with mlx hidden, the 228 torch tests pass and `train.py` imports.

### MLX behavior to know about

- **fp32 matmuls are TF32 by default.** On this GPU they carry 7.7e-4 relative error against
  float64; torch on CPU and MPS has 4e-7. `MLX_ENABLE_TF32=0` gives full fp32 at about twice
  the matmul time. `supermimic.mlx` sets it to 0 unless it is already set, so runs compare
  fairly with the MPS reference; set `MLX_ENABLE_TF32=1` to trade precision for speed.
- **Gathers are not bounds-checked.** An out-of-range index crashes the process (CPU) or may
  read garbage. The runner checks sim frame indices before they enter MLX.
- **Compiled kernels can exceed Metal's buffer limit** (`Too many inputs/outputs fused`).
  mjlab's per-component FK did; `fk.py` keeps vectors whole instead.
- **GPU slice updates copy the whole array.** Buffer inserts run on MLX's CPU stream, where
  they are in place (about 0.1 ms vs 2–4 ms per 0.6 GB field).
- **`mlx.optimizers.Muon`/`Adam` are not torch's** (coupled weight decay and a different lr
  scale; bias correction off), so `optim.py` implements torch's formulas.

### Parity (`tests/mlx/`, 197 tests; both MLX devices; TF32 off)

Relative Frobenius error per tensor against torch on the CPU, limit 1e-5.

| Check | Worst error seen |
|---|---|
| WM env rollout, 12 steps: every obs, reward, termination probability | 7.7e-7 |
| WM loss gradients | 9.8e-7 |
| BPTT / actor-critic gradients, horizons 4–32 | 2.5e-6 |
| Replay buffer windows, same random draws | exact |
| Whole run vs torch CPU, 33 sim steps before the first update | 1.3e-4 (closed loop) |

At horizon 32 torch's own fp32 gradients sit up to 2.5e-6 from float64, so MLX is at
fp32's floor. Checks held to a looser bound, each justified in the test:

- `rotation_error_magnitude` gradient near 180°: acos' diverges; torch's own fp32 is 7.8e-3
  from float64 there (MLX 9.2e-3). Bound: 4× torch's own error.
- The *change* in weights over an update: 1e-3 (1e-4 for the optimizer alone). The weights
  themselves meet 1e-5. Adam's first step is `lr·g/(|g| + 1e-8)`, so an element with |g|
  below 1e-8 turns rounding into a different step; one or two such elements are >99% of the
  difference (at most 7e-4). Elements with |g| > 1e-6 agree to 1e-6.
- Muon is compared with `Fp32NsMuon`, the fp32 Newton–Schulz reference, as agreed.

Six deliberate bugs (clip-end hold, termination threshold, substep coefficient, velocity
window, history padding, joint-limit weight) each made the rollout test fail or crash.

### Runs

- Smoke (above): completes; a repeat is bit-identical.
- 43 updates (`--runner.replay-ratio 128`, seed 1): all finite. Last-10 means, MLX / torch
  CPU with fp32 Muon: WM loss 1.15 / 1.24, imagined reward 0.57 / 0.47. The streams of replay
  draws differ, as for CPU vs MPS.
- Also trained: proprio + history 3 + 25% velocity slots (ONNX export included), and the
  `bptt` learner (set in code; the CLI does not expose it).

### Speed and memory, first look (untuned; one machine, single runs)

| Policy update | Smoke size (256 × H16) | Full default size (4096 × H32) |
|---|---|---|
| Actor step | 278 ms | 2.7 s |
| — with TF32 on | 281 ms | 1.7 s |
| Critic fit (20 steps) | 29 ms | 260 ms |
| Peak MLX memory | 0.4 GB | **37.5 GB** |

In the 43-update run the steady policy update took 314 ms (torch CPU 479 ms) and the WM
update 41 ms (torch CPU 38 ms). `mx.compile` halves the actor step (562 → 278 ms). The
full-size row uses synthetic batches and the default network widths; with the replay buffer
(about 2 GB) and the sim on top, it leaves little of the 48 GB free.

### Known limitations

- gencoord only.
- `timed_train.py` patches the torch learners, so it does not time MLX runs yet.
- `play.py` on an MLX checkpoint has not been run; the checkpoint test covers the weights.

## Stage 3: training for real on MLX

**Result: the MLX run learns the 4-minute motion in about 2 hours, and MLX trains 2.1×
faster than torch on MPS at the same settings.** Tests: **502 passed** (242 with mlx hidden).

Config (both backends): 256 envs, dynamics 1024×3, actor 1024/512/256, WM 2 × 1024 windows,
policy 1024 × H24, `--runner.replay-ratio 32` (one update per two sim steps), seed 1. MPS
adds `--sim-device cpu --device mps --runner.muon-ns-fp32 True`; MLX adds `--runner.backend mlx`.
TF32 off.

### MLX vs MPS, 4,000 iterations

| | MLX | torch on MPS |
|---|---|---|
| Wall time | **20.7 min** | 44.3 min |
| Per iteration (median) | **310 ms** | 659 ms |
| — simulation and the actor's forward pass | 88 ms | 98 ms |
| — world-model update | 40 ms | 56 ms |
| — policy update | 183 ms | 506 ms |
| Peak memory footprint (`/usr/bin/time -l`) | 6.1 GB (resumed run, 200 iterations) | 5.7 GB |
| Evaluation: no fall in 10 s | 85.6% | 80.4% |
| Evaluation: normalized return | 0.637 | 0.580 |
| Evaluation: body position error | 5.7 cm | 6.5 cm |
| Evaluation: joint RMS error | 0.178 rad | 0.163 rad |

![MLX vs MPS curves](docs/porting/stage3_mlx_vs_mps.png)

The evaluations are 1,024 rollouts from random frames (seeds 1 and 2). One training run per
backend, and the streams of replay draws differ, so the evaluation gap may be noise. During
part of the MPS run a viewer and short tests also ran; they slowed it by about 2%.

### The long MLX run

| Iteration | No fall in 10 s | Normalized return | Body position | Root position | Joint RMS |
|---|---|---|---|---|---|
| 4,000 | 85.6% | 0.637 | 5.7 cm | 64 cm | 0.178 rad |
| 22,000 | 98.6% | 0.829 | 4.3 cm | 28 cm | 0.091 rad |
| 38,000 | 98.3% | 0.835 | 4.1 cm | 29 cm | 0.093 rad |

Flat after about 22,000 iterations (about 2 hours). On a 20 W charger the battery drained and
training slowed 3×; a 140 W charger fixed it.

### Memory: `--runner.mlx-grad-checkpoint`

Recomputes each imagined step in the backward pass. Full default size (4096 × H32): 37.5 GB →
4.0 GB, 2.7 s → 3.4 s per actor step, gradients equal to 1e-7. `mx.checkpoint` has two traps:
it differentiates every input (so integer indices need `mx.stop_gradient`), and **it silently
drops gradients when two outputs are the same array**.

### Simulation speed

The CPU sim tops out near 3,000 transitions/s at any env count (32 envs 14.7 ms/step, 256:
86.6, 1024: 327, 2048: 673), so more than 256 envs buys nothing.

### Local runs, without a W&B login

- Each run writes `run_config.json` and `metrics.jsonl` next to its checkpoints.
- `scripts/evaluate.py --log-dir DIR`: headless evaluation. `scripts/plot_training.py DIR...`:
  curves. `scripts/play.py TASK --log-dir DIR`: the viewer.
- **Fixed upstream hang:** an offline run blocked at its second checkpoint, because pruning old
  artifacts calls `wandb.Api()`, which asks for a login on the terminal.

### Stopping and resuming

Ctrl-C (or `kill`) saves and stops; `train.py TASK --resume DIR` continues in the same log dir.
Each save also writes `resume.pt` atomically: weights, optimizer state, reset-sampler state and
counters. The settings come from `run_config.json`; options given with `--resume` override
them. Of the `--env` options only the seed is kept.

- The replay buffer is not saved (2 GB at full size). A resumed run refills it first: 1,000
  iterations without training, about 90 s at 256 envs.
- Resumed runs are not bit-identical to uninterrupted ones: the sim restarts its episodes.
- W&B gets a new run.
- Checked end to end on MLX, MPS and CPU. Not checked on CUDA.

### Known limitations

- CUDA is untested throughout (no NVIDIA GPU here).
- One motion and one seed; evaluation has no pushes or sensor noise.
- `timed_train.py` still does not time MLX runs; `metrics.jsonl` has the per-phase times.
