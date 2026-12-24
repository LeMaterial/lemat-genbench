#!/bin/bash
# Submit slurm_run.sbatch for catalog models. Every per-model setting (search bounds, granularity, trials,
# adapter_args, search paths, time limit) is read from models.yaml; paths there sit under $TIMING_ROOT (see stage.sh).
# Usage:
#   MODEL_PY=/path/to/env/bin/python TIMING_ROOT=/path/to/timing-work [PARTITION=gpu] [CONSTRAINT=l4] [ACCOUNT=...] \
#     bash leaderboard/timing/submit_slurm.sh chemeleon2__mp20__fresh plaidpp__mp20__fresh ...
#   bash leaderboard/timing/submit_slurm.sh all
set -euo pipefail

ROOT=${TIMING_ROOT:?Set TIMING_ROOT=<folder holding repos/, ckpts/ and hf_deps/>}
: "${MODEL_PY:?Set MODEL_PY=<python of the model environment>}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TIMING_DIR="$REPO/leaderboard/timing"
mkdir -p "$ROOT/logs"

[ $# -gt 0 ] || { echo "Pass model IDs from models.yaml, or all" >&2; exit 2; }

# One "<id> <slurm_time>" line per requested model; unknown IDs fail here, before anything is submitted.
JOBS=$("$MODEL_PY" - "$TIMING_DIR/models.yaml" "$@" <<'EOF'
import sys, yaml
models = {m["id"]: m for m in yaml.safe_load(open(sys.argv[1]))["models"]}
ids = list(models) if sys.argv[2:] == ["all"] else sys.argv[2:]
if unknown := [i for i in ids if i not in models]:
    sys.exit(f"Unknown model: {', '.join(unknown)}")
for i in ids:
    print(i, models[i].get("slurm_time", "02:00:00"))
EOF
)

while read -r model time_limit; do
  jid=$(TIMING_ROOT="$ROOT" REPO="$REPO" MODEL="$model" sbatch --parsable --export=ALL \
    ${PARTITION:+--partition="$PARTITION"} ${CONSTRAINT:+--constraint="$CONSTRAINT"} ${ACCOUNT:+--account="$ACCOUNT"} \
    --time="$time_limit" --job-name="timing-${model:0:11}" \
    --output="$ROOT/logs/timing-${model}-%j.log" \
    "$TIMING_DIR/slurm_run.sbatch")
  echo "submitted $model -> job $jid"
done <<< "$JOBS"
