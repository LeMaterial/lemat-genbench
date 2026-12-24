# Sampling compute timing

This tool measures how long a generative model takes to sample structures on one GPU and how much GPU memory it needs. It writes `leaderboard/local/compute.json`, which the board reads for its Compute tab.

For each model it:

1. Finds the largest batch size that fits in GPU memory, with a doubling ramp and then a binary search. Each probe runs in a fresh process, so an out-of-memory error never affects the next probe. A probe that goes over `--vram-cap-fraction` of total memory (default 0.95) counts as out of memory, and the batch size used is `--safety-factor` (default 0.95) times the largest one that fit. `--plateau-pct` stops the ramp once doubling the batch improves throughput by less than that percentage.
2. Runs warmup batches, then timed batches with CUDA synchronisation, at that batch size. If a timed batch runs out of memory, it retries with a batch 10% smaller. Model loading and warmup are timed separately and left out of the sampling time.
3. Records seconds per 1,000 structures (mean, std, 95% CI, median, p95), samples per second, peak memory from `torch.cuda` and `nvidia-smi`, and mean GPU use and power, in `<out-dir>/<model id>.json`.

`report` gathers these files into `REPORT.md`, `summary.csv` and `summary.json`, and with `--compute-json` adds them to the board's `compute.json`.

## Environments

`bench.py` needs only the standard library and PyYAML, so the repository environment runs it. Each model samples in its own environment, which you give with `--python` or the catalog's `python` field. That interpreter runs `worker.py` and the model's adapter, so it needs PyTorch and the model's code, but nothing from this repository. The tool adds no dependency to `lemat_genbench`.

## Usage

Run these commands from the repository root. Results go to `leaderboard/local/timing/` by default, which git ignores.

List the catalog, `models.yaml`, with each run's adapter, precision and the time recorded when it was sampled:

```sh
uv run --no-sync python leaderboard/timing/bench.py list
```

Check the pipeline on any CUDA GPU with the synthetic adapter, which needs only PyTorch:

```sh
uv run --no-sync python leaderboard/timing/bench.py run \
  --model synthetic_test --adapter synthetic \
  --adapter-args '{"extra_mib_per_sample": 32.0}' \
  --python .venv/bin/python --precision mixed --warmup 1 --trials 3 --out-dir /tmp/timing-check
```

A catalog model runs with the settings of the board's measurements: its search bounds, granularity, number of timed batches, `adapter_args` and search paths all come from `models.yaml`, with paths under `$TIMING_ROOT` (see [Slurm](#slurm)). Command-line options override them. Find the largest batch size for a catalog model without timing it:

```sh
TIMING_ROOT=/path/to/timing-work uv run --no-sync python leaderboard/timing/bench.py search \
  --model chemeleon2__mp20__fresh --python /path/to/chemeleon2-env/bin/python
```

Search and time it. `--batch-size` skips the search, and `--also-default-bs` also times the batch size used when the run was sampled:

```sh
TIMING_ROOT=/path/to/timing-work uv run --no-sync python leaderboard/timing/bench.py run \
  --model chemeleon2__mp20__fresh --python /path/to/chemeleon2-env/bin/python --plateau-pct 3
```

Write the report and add the successful runs to the board's file:

```sh
uv run --no-sync python leaderboard/timing/bench.py report \
  --results-dir leaderboard/local/timing --compute-json leaderboard/local/compute.json
```

`--compute-json` keys each run by its catalog `run_name`, the name the board knows it by, and stops without writing if a successful run has none. It replaces the entries of the runs in the results folder and keeps the others. Each entry holds:

| Key | Value |
| --- | --- |
| `gpu` | GPU name from `nvidia-smi` |
| `gpu_seconds_per_1000` | Mean seconds per 1,000 structures over the timed batches |
| `precision` | `fp32` (TF32 off) or `mixed` (TF32 on, and the autocast the model's recipe uses) |
| `batch_size` | Batch size of the timed batches |
| `peak_vram_gb` | Peak `torch.cuda.max_memory_allocated` while sampling, or the `nvidia-smi` peak when PyTorch saw no memory, as with JAX |

The board's numbers come from one NVIDIA L4 (24 GB), and it shows GPU-hours per 1,000 (m)SUN only for runs timed on an L4. Time new runs on an L4 so they compare with the rest; `report` warns in `REPORT.md` when its results mix GPUs.

## Adding a model

Write an adapter in `adapters/` that subclasses `SamplerAdapter` from `adapters/base.py`: `load()` puts the model on the GPU and `sample_batch(batch_size, seed)` generates one batch of raw structures and returns how many it made. Time only generation, without filtering or relaxation unless the model needs them to emit a crystal. Register it in `ADAPTER_MAP`, or pass `--adapter module.path:ClassName`. A model with its own sampling command can use the `generic_command` adapter instead:

```sh
--adapter generic_command --adapter-args '{"command": "python sample.py --n {batch_size} --seed {seed} --out {out_dir}"}'
```

Then add an entry to `models.yaml` with its `run_name`, adapter, `adapter_args`, precision, batch bounds and, if it needs them, `granularity`, `trials`, `probe_timeout`, `slurm_time` and `env` (extra `PYTHONPATH` or `LD_LIBRARY_PATH` entries, put in front of the inherited ones).

## Slurm

`slurm_run.sbatch` times one model. Submit it from the repository root with your cluster's partition and account flags, and `MODEL`, `MODEL_PY` and `TIMING_ROOT` in the environment; its header lists the optional overrides. `submit_slurm.sh` submits it for one or more catalog models, or `all`, with each model's `slurm_time` (`PARTITION`, `CONSTRAINT` and `ACCOUNT` are optional). Both expect the model repositories, checkpoints and shared extra packages under `$TIMING_ROOT/repos`, `$TIMING_ROOT/ckpts` and `$TIMING_ROOT/hf_deps`. `stage.sh` downloads the public ones at pinned commits. The other checkpoints, including the unpublished `orbitol__alexmp20__fresh` and `symmcd_retrained__mp20__fresh`, are staged by hand at the paths `models.yaml` names.

```sh
MODEL_PY=/path/to/env/bin/python TIMING_ROOT=/path/to/timing-work bash leaderboard/timing/stage.sh chemeleon2
MODEL_PY=/path/to/env/bin/python TIMING_ROOT=/path/to/timing-work PARTITION=gpu \
  bash leaderboard/timing/submit_slurm.sh chemeleon2__mp20__fresh chemeleon2__alexmp20__fresh
```

## Files

| File | Purpose |
| --- | --- |
| `bench.py` | Command line: `list`, `search`, `run`, `report` |
| `search.py` | Largest batch size search, one process per probe |
| `worker.py` | Loads and samples a model inside its own environment |
| `protocol.py` | Precision settings, `nvidia-smi` monitor, out-of-memory detection, statistics |
| `models.yaml` | Catalog of the board's generative runs |
| `adapters/` | One sampler per model family, plus `generic_command` and `synthetic` |
| `slurm_run.sbatch`, `submit_slurm.sh`, `stage.sh` | Slurm job, batch submitter and staging of repositories and checkpoints |
| `test_bench.py` | Checks that `report --compute-json` writes what the board reads |
