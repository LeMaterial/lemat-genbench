#!/bin/bash
# Submit slurm_run.sbatch for catalog models with the search bounds and adapter_args used for the board's
# L4 measurements. Repos, checkpoints and shared deps are expected under $TIMING_ROOT (see stage.sh).
# Usage:
#   MODEL_PY=/path/to/env/bin/python TIMING_ROOT=/path/to/timing-work [PARTITION=gpu] [CONSTRAINT=l4] [ACCOUNT=...] \
#     bash leaderboard/timing/submit_slurm.sh chemeleon2__mp20__fresh plaidpp__mp20__fresh ...
#   bash leaderboard/timing/submit_slurm.sh wave2     # chemeleon2 (x2), plaidpp, llamat2, llamat3, diffcsp, adit
#   bash leaderboard/timing/submit_slurm.sh wave3     # crystalite, omatg, zatom_1_wd, mattergen, diffcsp_pp, sgequidiff, miad, sgfm, wyformer, alm
set -euo pipefail

ROOT=${TIMING_ROOT:?Set TIMING_ROOT=<folder holding repos/, ckpts/ and hf_deps/>}
: "${MODEL_PY:?Set MODEL_PY=<python of the model environment>}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SBATCH_SCRIPT="$REPO/leaderboard/timing/slurm_run.sbatch"
mkdir -p "$ROOT/logs"

submit_one() {
  local model=$1 start_bs=$2 max_bs=$3 gran=$4 trials=$5 extra_py=$6 adapter_args=$7 time_lim=${8:-02:00:00} probe_to=${9:-600}
  local short="${model%%__*}"
  local tag="${model#*$short}"
  tag="${tag//__/-}"
  local jname="timing-${short}${tag}"
  jname="${jname:0:18}"

  TIMING_ROOT="$ROOT" \
  REPO="$REPO" \
  MODEL="$model" \
  START_BS="$start_bs" \
  MAX_BS="$max_bs" \
  GRANULARITY="$gran" \
  TRIALS="${TRIALS_OVERRIDE:-3}" \
  WARMUP=1 \
  ALSO_DEFAULT="${ALSO_DEFAULT:-0}" \
  PLATEAU_PCT="${PLATEAU_PCT:-3.0}" \
  PROBE_TIMEOUT="$probe_to" \
  EXTRA_PYTHONPATH="$extra_py" \
  ADAPTER_ARGS="$adapter_args" \
  sbatch --parsable --export=ALL \
    ${PARTITION:+--partition="$PARTITION"} ${CONSTRAINT:+--constraint="$CONSTRAINT"} ${ACCOUNT:+--account="$ACCOUNT"} \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=29G --time="$time_lim" \
    --job-name="$jname" \
    --output="$ROOT/logs/timing-${model}-%j.log" \
    "$SBATCH_SCRIPT"
}

dispatch_model() {
  local m=$1
  local deps="$ROOT/hf_deps"
  local repos="$ROOT/repos"
  local ckpts="$ROOT/ckpts"

  case "$m" in
    crystallm_pi__mp20__fresh)
      submit_one "$m" 64 1024 8 5 "$deps" "" ;;
    crystallm_pi__alexmp20__fresh)
      submit_one "$m" 64 1024 8 5 "$deps" "" ;;
    matra_genoa__mp__fresh)
      submit_one "$m" 64 2048 8 5 "$deps" \
        "{\"repo_dir\":\"$repos/matra-genoa\",\"ckpt_path\":\"$ckpts/matraMP.ckpt\"}" ;;
    crystallm__mp20__fresh)
      submit_one "$m" 16 256 8 3 "$deps" \
        "{\"repo_dir\":\"$repos/CrystaLLM\",\"ckpt_path\":\"$ckpts/crystallm_mp_20_large/cif_model_mp_20_large/ckpt.pt\",\"prompt\":\"data_\",\"temperature\":0.7,\"top_k\":30,\"max_new_tokens\":3000,\"compile\":true}" \
        03:00:00 900 ;;
    chemeleon1__mp20__fresh)
      submit_one "$m" 256 4096 16 5 "$deps:$repos/chemeleon-dng" \
        "{\"repo_dir\":\"$repos/chemeleon-dng\",\"ckpt_path\":\"$ckpts/chemeleon_dng/ckpts/chemeleon_dng_mp_20_v0.0.2.ckpt\",\"task\":\"dng\",\"num_atom_distribution\":\"mp-20\"}" ;;
    chemeleon1__alexmp20__fresh)
      submit_one "$m" 256 4096 16 5 "$deps:$repos/chemeleon-dng" \
        "{\"repo_dir\":\"$repos/chemeleon-dng\",\"ckpt_path\":\"$ckpts/chemeleon_dng/ckpts/chemeleon_dng_alex_mp_20_v0.0.2.ckpt\",\"task\":\"dng\",\"num_atom_distribution\":\"mp-20\"}" ;;
    crystalflow__mp20__fresh)
      submit_one "$m" 256 4096 16 5 "$deps:$repos/CrystalFlow:$repos/CrystalFlow/scripts" \
        "{\"repo_dir\":\"$repos/CrystalFlow\",\"ckpt_dir\":\"$ckpts/crystalflow/ckpt-v1.0.0/DNG-mp-20\",\"dataset\":\"mp_20\",\"ode_int_steps\":100}" ;;
    chemeleon2__mp20__fresh)
      submit_one "$m" 256 8192 32 5 "$deps:$repos/chemeleon2" \
        "{\"repo_dir\":\"$repos/chemeleon2\",\"ldm_ckpt_path\":\"$ckpts/chemeleon2/mp_20/ldm/ldm_rl_dng_xxq3a0mn.ckpt\",\"vae_ckpt_path\":\"$ckpts/chemeleon2/mp_20/vae/dng_m4owq4i5_v0.ckpt\",\"num_atom_distribution\":\"mp-20\",\"sampler\":\"ddim\",\"sampling_steps\":50,\"cfg_scale\":2.0}" ;;
    chemeleon2__alexmp20__fresh)
      submit_one "$m" 256 8192 32 5 "$deps:$repos/chemeleon2" \
        "{\"repo_dir\":\"$repos/chemeleon2\",\"ldm_ckpt_path\":\"$ckpts/chemeleon2/alex_mp_20/ldm/ldm_rl_dng_tuor5vgd.ckpt\",\"vae_ckpt_path\":\"$ckpts/chemeleon2/alex_mp_20/vae/dng_j1jgz9t0_v1.ckpt\",\"num_atom_distribution\":\"mp-20\",\"sampler\":\"ddim\",\"sampling_steps\":50,\"cfg_scale\":2.0}" ;;
    adit__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/adit" \
        "{\"repo_dir\":\"$repos/adit\",\"ldm_ckpt_path\":\"$ckpts/adit/ldm.ckpt\",\"vae_ckpt_path\":\"$ckpts/adit/vae.ckpt\",\"num_timesteps\":500,\"cfg_scale\":2.0,\"dataset_idx\":0}" ;;
    plaidpp__mp20__fresh)
      submit_one "$m" 16 512 8 3 "$deps" "" 03:00:00 900 ;;
    llamat2__mp20__fresh)
      submit_one "$m" 8 256 4 3 "$deps" "" 03:00:00 900 ;;
    llamat3__mp20__fresh)
      submit_one "$m" 8 256 4 3 "$deps" "" 03:00:00 900 ;;
    diffcsp__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/DiffCSP:$repos/DiffCSP/scripts" \
        "{\"repo_dir\":\"$repos/DiffCSP\",\"ckpt_dir\":\"$ckpts/diffcsp\",\"dataset\":\"mp_20\",\"step_lr\":5e-6,\"variant\":\"diffcsp\"}" ;;
    diffcsp_pp__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/DiffCSP-PP:$repos/DiffCSP-PP/scripts" \
        "{\"repo_dir\":\"$repos/DiffCSP-PP\",\"ckpt_dir\":\"$ckpts/diffcsp_pp/mp_gen\",\"dataset\":\"mp_20\",\"step_lr\":5e-6,\"variant\":\"diffcsp_pp\"}" ;;
    crystalite__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/crystalite" \
        "{\"repo_dir\":\"$repos/crystalite\",\"ckpt_path\":\"$ckpts/crystalite/best.pt\",\"dataset_name\":\"mp20\",\"nmax\":20,\"sample_num_steps\":150,\"sample_mode\":\"ema\"}" ;;
    mattergen__mp20__fresh)
      submit_one "$m" 16 512 8 3 "$deps:$repos/mattergen" \
        "{\"repo_dir\":\"$repos/mattergen\",\"model_path\":\"$ckpts/mattergen/mp_20_base\",\"pretrained_name\":\"mp_20_base\",\"sampling_config_name\":\"default\",\"diffusion_guidance_factor\":0.0}" 03:00:00 900 ;;
    omatg__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/OMatG" \
        "{\"repo_dir\":\"$repos/OMatG\",\"ckpt_path\":\"$ckpts/omatg/checkpoint.ckpt\",\"config_path\":\"$ckpts/omatg/train.yaml\",\"integration_time_steps\":840}" ;;
    zatom_1_wd__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/zatom" \
        "{\"repo_dir\":\"$repos/zatom\",\"ckpt_path\":\"$ckpts/zatom/zatom_1_wd_joint_pretraining_paper_weights.ckpt\",\"steps\":100,\"cfg_scale\":0.0}" ;;
    sgequidiff__mp20__fresh)
      submit_one "$m" 128 4096 16 5 "$deps:$repos/sgequidiff/src:$repos/sgequidiff/scripts:$repos/sgequidiff" \
        "{\"repo_dir\":\"$repos/sgequidiff\",\"ckpt_dir\":\"$ckpts/sgequidiff\",\"load_best_submodules\":true,\"temperature\":1.0}" ;;
    miad__mp20__fresh)
      submit_one "$m" 64 2048 16 3 "$deps:$repos/miad/lib:$repos/miad" \
        "{\"repo_dir\":\"$repos/miad\",\"ckpt_path\":\"$ckpts/miad/miad_mp20_epoch8000.pt\",\"diffusion_steps\":1000}" 02:00:00 900 ;;
    sgfm__mp20__fresh)
      TRIALS_OVERRIDE=10 submit_one "$m" 1 1 1 10 "$deps:$repos/SGFM/src:$repos/SGFM" \
        "{\"repo_dir\":\"$repos/SGFM\",\"ckpt_dir\":\"$ckpts/sgfm\",\"num_steps\":500,\"slope_k\":3.0,\"slope_x\":5.0}" 02:00:00 600 ;;
    wyformer__mp20__fresh)
      submit_one "$m" 64 256 16 3 "$deps:$repos/WyckoffTransformer/src:$repos/DiffCSP-PP:$repos/DiffCSP-PP/scripts" \
        "{\"wyformer_repo_dir\":\"$repos/WyckoffTransformer\",\"wyformer_model_path\":\"kazeevn/WyFormer-MP20\",\"diffcsp_pp_repo_dir\":\"$repos/DiffCSP-PP\",\"diffcsp_pp_ckpt_dir\":\"$ckpts/diffcsp_pp/mp_csp\",\"gene_device\":\"cpu\",\"temperature\":1.0,\"step_lr\":1e-5}" 03:00:00 900 ;;
    alm__alexmp20__fresh)
      submit_one "$m" 4 128 4 3 "$ROOT/alm_deps:$deps:$repos/mattergen_alm:$repos/alm/src:$repos/alm/src/alm:$repos/alm/src/alm/utils:$repos/alm/src/alm/inference:$repos/alm/src/alm/eval/lib:$repos/alm/src/alm/train" \
        "{\"repo_dir\":\"$repos/alm\",\"mattergen_repo_dir\":\"$repos/mattergen_alm\",\"alm_checkpoint\":\"$ckpts/alm/alm-gen\",\"atoms_mapper\":\"$ckpts/alm/alm-gen/atoms_mapper.pt\",\"mattergen_pretrained\":\"mattergen_base\",\"attn_implementation\":\"sdpa\",\"guidance_factor\":0.5,\"prompt\":\"__unconditional__\"}" 04:00:00 1200 ;;
    orbitol__mp20__fresh)
      submit_one "$m" 256 4096 32 3 "$deps:$repos/orbitol" \
        "{\"repo_dir\":\"$repos/orbitol\",\"core_root\":\"$repos/crystalite_03603fe\",\"data_home\":\"$ckpts/orbitol\",\"ckpt_path\":\"$ckpts/orbitol/checkpoints/mp20_x_postper_2500k/step_1500000.pt\",\"sample_num_steps\":25,\"S_churn\":10.0,\"sigma_min\":0.01,\"sigma_max\":3.0,\"use_packed\":false}" ;;
    orbitol__alexmp20__fresh)
      submit_one "$m" 128 4096 32 3 "$deps:$repos/orbitol" \
        "{\"repo_dir\":\"$repos/orbitol\",\"core_root\":\"$repos/crystalite_03603fe\",\"data_home\":\"$ckpts/orbitol\",\"ckpt_path\":\"$ckpts/orbitol/checkpoints/mp20_x_postper_2500k/step_1500000.pt\",\"sample_num_steps\":150,\"S_churn\":60.0,\"sigma_min\":0.002,\"sigma_max\":80.0,\"use_packed\":false}" ;;
    crystalformer__mp20__release)
      EXTRA_LD_LIBRARY_PATH="$ROOT/jax_deps/nvidia/cudnn/lib:$ROOT/jax_deps/nvidia/cublas/lib:$ROOT/jax_deps/nvidia/cusolver/lib:$ROOT/jax_deps/nvidia/cusparse/lib:$ROOT/jax_deps/nvidia/cufft/lib" \
      submit_one "$m" 128 4096 32 3 "$ROOT/jax_deps:$deps:$repos/CrystalFormer" \
        "{\"repo_dir\":\"$repos/CrystalFormer\",\"ckpt_path\":\"$ckpts/crystalformer/mp20/epoch_009800.pkl\",\"Nf\":5,\"Kx\":16,\"Kl\":4,\"n_max\":21,\"h0_size\":256,\"num_layers\":4,\"num_heads\":8,\"key_size\":32,\"model_size\":64,\"embed_size\":32,\"atom_types\":119,\"wyck_types\":28,\"top_p\":1.0,\"temperature\":1.0}" ;;
    symmcd_retrained__mp20__fresh)
      submit_one "$m" 128 4096 16 3 "$deps:$repos/SymmCD:$repos/SymmCD/scripts" \
        "{\"repo_dir\":\"$repos/SymmCD\",\"step_lr\":1e-5}" 03:00:00 900 ;;
    mattergen_atomreps__alexmp20__fresh)
      submit_one "$m" 16 512 8 3 "$deps:$repos/mattergen" \
        "{\"repo_dir\":\"$repos/mattergen\",\"model_path\":\"$ckpts/mattergen/mattergen_base\",\"pretrained_name\":\"mattergen_base\",\"sampling_config_name\":\"default\",\"diffusion_guidance_factor\":0.0}" 03:00:00 900 ;;
    *)
      echo "Unknown model: $m" >&2
      return 1 ;;
  esac
}

if [ $# -eq 0 ]; then
  echo "Pass model IDs or wave2 / wave3" >&2
  exit 2
fi

MODELS=()
for arg in "$@"; do
  case "$arg" in
    fast)
      MODELS+=(chemeleon2__mp20__fresh chemeleon2__alexmp20__fresh zatom_1_wd__mp20__fresh crystalite__mp20__fresh plaidpp__mp20__fresh omatg__mp20__fresh adit__mp20__fresh sgequidiff__mp20__fresh)
      ;;
    wave2)
      MODELS+=(chemeleon2__mp20__fresh chemeleon2__alexmp20__fresh plaidpp__mp20__fresh llamat2__mp20__fresh llamat3__mp20__fresh adit__mp20__fresh diffcsp__mp20__fresh)
      ;;
    wave3)
      MODELS+=(crystalite__mp20__fresh omatg__mp20__fresh zatom_1_wd__mp20__fresh mattergen__mp20__fresh diffcsp_pp__mp20__fresh sgequidiff__mp20__fresh miad__mp20__fresh sgfm__mp20__fresh wyformer__mp20__fresh alm__alexmp20__fresh)
      ;;
    *)
      MODELS+=("$arg")
      ;;
  esac
done

for m in "${MODELS[@]}"; do
  jid=$(dispatch_model "$m")
  echo "submitted $m -> job $jid"
done
