#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=29G
#SBATCH --time=06:00:00
#SBATCH --job-name=genbench-timing
#
# Max batch size search + timed sampling for one catalog model on one GPU.
# Submit from the repository root, adding your cluster's partition/account flags:
#   sbatch --export=ALL,MODEL=chemeleon2__mp20__fresh,MODEL_PY=/path/to/env/bin/python,TIMING_ROOT=/path/to/timing-work \
#     --output=logs/timing-%j.log leaderboard/timing/slurm_run.sbatch
#
# MODEL_PY runs both bench.py (needs PyYAML) and the model's worker (needs torch and the model code).
# TIMING_ROOT holds repos/, ckpts/, hf_deps/ (see stage.sh), the caches and results/.
# Optional: OUT_DIR PRECISION TRIALS WARMUP START_BS MAX_BS GRANULARITY SAFETY_FACTOR VRAM_CAP
#           PLATEAU_PCT PROBE_TIMEOUT ALSO_DEFAULT=1 ADAPTER ADAPTER_ARGS EXTRA_PYTHONPATH EXTRA_LD_LIBRARY_PATH
set -euo pipefail

: "${MODEL:?Set MODEL=<model id from leaderboard/timing/models.yaml>}"
: "${MODEL_PY:?Set MODEL_PY=<python of the model environment>}"
: "${TIMING_ROOT:?Set TIMING_ROOT=<folder for repos, checkpoints, caches and results>}"
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
TIMING_DIR=$REPO/leaderboard/timing
OUT_DIR=${OUT_DIR:-$TIMING_ROOT/results}
PRECISION=${PRECISION:-auto}
TRIALS=${TRIALS:-3}
WARMUP=${WARMUP:-1}
START_BS=${START_BS:-}
MAX_BS=${MAX_BS:-}
GRANULARITY=${GRANULARITY:-8}
SAFETY_FACTOR=${SAFETY_FACTOR:-0.95}
VRAM_CAP=${VRAM_CAP:-0.95}
PLATEAU_PCT=${PLATEAU_PCT:-3.0}
PROBE_TIMEOUT=${PROBE_TIMEOUT:-600}
ALSO_DEFAULT=${ALSO_DEFAULT:-0}

[ -f "$TIMING_DIR/bench.py" ] || { echo "No $TIMING_DIR/bench.py: submit from the repository root or set REPO" >&2; exit 2; }
mkdir -p "$OUT_DIR" "$TIMING_ROOT/cache/hf"
export HF_HOME=${HF_HOME:-$TIMING_ROOT/cache/hf}
export TORCH_HOME=${TORCH_HOME:-$TIMING_ROOT/cache/torch}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$TIMING_ROOT/cache/xdg}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS

if [ -n "${EXTRA_PYTHONPATH:-}" ]; then
  export PYTHONPATH="$EXTRA_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ -n "${EXTRA_LD_LIBRARY_PATH:-}" ]; then
  export LD_LIBRARY_PATH="$EXTRA_LD_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "job_id=${SLURM_JOB_ID:-local} model=$MODEL"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

ARGS=(
  "$MODEL_PY" "$TIMING_DIR/bench.py"
  run
  --model "$MODEL"
  --python "$MODEL_PY"
  --precision "$PRECISION"
  --warmup "$WARMUP"
  --trials "$TRIALS"
  --granularity "$GRANULARITY"
  --safety-factor "$SAFETY_FACTOR"
  --vram-cap-fraction "$VRAM_CAP"
  --probe-timeout "$PROBE_TIMEOUT"
  --out-dir "$OUT_DIR"
)
[ -n "$START_BS" ] && ARGS+=(--start-bs "$START_BS")
[ -n "$MAX_BS" ] && ARGS+=(--max-bs "$MAX_BS")
[ -n "$PLATEAU_PCT" ] && ARGS+=(--plateau-pct "$PLATEAU_PCT")
[ -n "${ADAPTER:-}" ] && ARGS+=(--adapter "$ADAPTER")
[ -n "${ADAPTER_ARGS:-}" ] && ARGS+=(--adapter-args "$ADAPTER_ARGS")
[ "$ALSO_DEFAULT" = "1" ] && ARGS+=(--also-default-bs)

"${ARGS[@]}"
"$MODEL_PY" "$TIMING_DIR/bench.py" report --results-dir "$OUT_DIR"
