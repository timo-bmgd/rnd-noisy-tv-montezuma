# rnd-noisy-tv-montezuma

Production pipeline for a noisy-TV experiment on **Montezuma's Revenge** (`ALE/MontezumaRevenge-v5`): does Random Network Distillation's curiosity get *captured* when a synthetic noise patch ("TV") is injected into the observations?

Two capture modes are measured:

- **Signal capture** — intrinsic reward stays dominated by the patch; the RND predictor never catches up.
- **Behavioral capture** — the agent learns to *seek* the stochasticity (e.g. presses a "TV remote" action) instead of exploring.

## Conditions (`--tv-mode`)

| Mode | Meaning |
|---|---|
| `off` | Baseline — the TV wrapper is not constructed at all; behavior is byte-identical to a plain run |
| `remote` | **Primary condition** — an extra NOOP-mapped action resamples the noise patch (agent-controllable TV) |
| `sham-remote` | Action-space control — same extra action, but no patch is ever shown |
| `static` | Signal-degradation ablation — patch always on, no behavioral channel |

Key metrics in TensorBoard: `charts/tv_action_frac` (fraction of steps pressing the remote; chance = 1/19 ≈ 0.053 — sustained ≫ chance indicates behavioral capture) and `charts/tv_intrinsic_share` (share of intrinsic reward attributable to the TV region). `src/agents/ppo.py` with the same `--tv-mode` flags is the no-curiosity control: PPO has no intrinsic reward, so behavioral capture should *not* occur there.

## Layout

```
src/agents/base.py       shared: NatureCNN, make_env wrapper stack, NoisyTVWrapper, RoomTracker,
                         NewRoomRecorder, compute_gae, resume guards
src/agents/rnd.py        PPO + RND (dual value heads, intrinsic/extrinsic returns), runnable script
src/agents/ppo.py        PPO baseline/control, runnable script
scripts/analyze_runs.py  batch TensorBoard analysis: overlay charts + summary tables
slurm/                   HPC scripts: setup_hpc.sh (one-time env), run_rnd_tv.slurm, run_ppo_tv.slurm
```

## Setup

Python ≥ 3.11. With CUDA 12.4:

```bash
pip install -r requirements.txt
```

The Atari ROMs ship inside the pinned `ale-py` wheel — no separate ROM download step. macOS / CPU-only: drop the `+cu124` suffix and the `--extra-index-url` line from `requirements.txt` (plain `torch==2.8.0`).

**HPC (conda, no python/cuda modules):** run once on the login node:

```bash
bash slurm/setup_hpc.sh
```

It creates a conda env at `$CONDA_ENV_PREFIX` (default `/scratch/$USER/conda-envs/montezuma`), installs torch separately with a configurable CUDA tag, then installs the remaining pins from `requirements.txt`. The torch wheel's CUDA tag must be ≤ the node's driver CUDA version (`nvidia-smi`, top right), and tag and torch version are coupled:

| Driver CUDA | Override |
|---|---|
| ≥ 12.8 | `TORCH_CUDA_TAG=cu128 TORCH_VERSION=2.8.0` (default) |
| 12.6 / 12.7 | `TORCH_CUDA_TAG=cu126 TORCH_VERSION=2.8.0` |
| 12.4 / 12.5 | `TORCH_CUDA_TAG=cu124 TORCH_VERSION=2.6.0` |
| 12.1 – 12.3 | `TORCH_CUDA_TAG=cu121 TORCH_VERSION=2.5.1` |

## Running

Always run from the **repository root** (the agents put `src/` on `sys.path` relative to it):

```bash
python src/agents/rnd.py --tv-mode remote --total-timesteps 10000000 --num-envs 8 \
    --capture-video --record-room-discovery --checkpoint-interval 100
python src/agents/ppo.py --tv-mode remote --total-timesteps 10000000 --num-envs 8
tensorboard --logdir runs
```

`--help` on either script lists all flags. Noteworthy ones: `--tv-size`, `--tv-position`, `--tv-refresh-every` (TV geometry/dynamics), `--seed`, `--track` (Weights & Biases), `--runs-dir`/`--videos-dir`/`--checkpoint-dir`, `--resume <ckpt>`, `--auto-stop` (on by default: halts on a sustained policy-collapse signature and exits with code 42).

### Slurm

Submit from the repository root — `#SBATCH --output=slurm-logs/...` and `PROJECT_DIR` (via `SLURM_SUBMIT_DIR`) both assume it; `slurm-logs/` is committed so it always exists:

```bash
sbatch --export=ALL,SEED=1,TV_MODE=remote slurm/run_rnd_tv.slurm
sbatch --export=ALL,SEED=1,TV_MODE=off    slurm/run_rnd_tv.slurm
sbatch --export=ALL,SEED=1,TV_MODE=remote slurm/run_ppo_tv.slurm
```

`TV_MODE` is required (`off|static|remote|sham-remote`). Optional env vars: `SEED` (default 1), `TOTAL_TIMESTEPS` (default 10000000), `NUM_ENVS` (default 32 — matched to `--cpus-per-task=32`; `AsyncVectorEnv` spawns one subprocess per env), `CONDA_ENV_PREFIX`, `SCRATCH` (runs/videos/checkpoints land under `$SCRATCH/montezuma/`). To extend a walltime-truncated run, resubmit with `RESUME_FROM=<...>/checkpoints/<run_name>/ckpt_XXXXXX.pt` and the **same** `TV_MODE`.

## Behavior notes

- **Wrapper stack** (built by `make_env` in `src/agents/base.py`): `ALE env → RoomTracker → AtariPreprocessing → [NoisyTVWrapper] → FrameStackObservation → RecordEpisodeStatistics → [ClipReward] → [RecordVideo / NewRoomRecorder]`. `NoisyTVWrapper` *must* sit between `AtariPreprocessing` and `FrameStackObservation`: `AtariPreprocessing` reads the screen straight from the ALE object, so a wrapper below it never affects the processed observations. `ClipReward` sits after `RecordEpisodeStatistics`, so logged episodic return is always the true game score; only the training reward is clipped to [-1, 1].
- **NoisyTVWrapper**: stamps a per-pixel uniform noise patch into the 84×84 frame (`--tv-size`, `--tv-position`); in `remote`/`sham-remote` it extends the action space by one NOOP-mapped action — the **last** action index is the remote. The patch is composited into `render()` so it shows in recorded videos.
- **NatureCNN**: Nature-DQN backbone, `(N, 4, 84, 84)` uint8 → `(N, 512)`.
- **Resume guard**: `--resume` aborts if the checkpoint's `--tv-*` flags differ from the CLI's — `remote` and `sham-remote` load into identical network shapes, so a mismatch would silently swap the experiment. Resume derives the run name from the checkpoint path, so `--checkpoint-dir` must match the original run's.
- **GAE**: `compute_gae` masks correctly for gymnasium 1.x `NEXT_STEP` autoreset (values/advantages at reset boundaries are not bootstrapped across episodes).
- **RoomTracker** reads the current room from Atari RAM byte 3; `NewRoomRecorder` writes an mp4 only when an episode beats the previous rooms-visited high-water mark (`--record-room-discovery`).
- `--overlay-video` is **not supported** in this export (the overlay module is intentionally omitted); use `--capture-video`.

## Analysis

```bash
python scripts/analyze_runs.py --logdir <dir-whose-subdirs-are-runs>
```

Writes overlaid per-metric charts and a multi-panel `_overview.png` into `<logdir>/figures/`, plus derived-events tables (`summary.md`, `summary.csv`). Caveat: `charts/rooms_visited` is a *per-episode* distinct-room count (resets each episode) — read `figures/charts__rooms_furthest_cummax.png` for exploration progress over time.
