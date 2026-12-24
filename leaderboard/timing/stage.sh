#!/bin/bash
# Idempotently stage pinned public repos, checkpoints and shared lightweight deps under $TIMING_ROOT.
# Usage: MODEL_PY=/path/to/env/bin/python TIMING_ROOT=/path/to/timing-work \
#   bash leaderboard/timing/stage.sh [all|deps|chemeleon2|adit|diffcsp|diffcsp_pp|crystalite|omatg|zatom|sgequidiff|miad|sgfm|wyformer|mattergen|alm]
set -euo pipefail

ROOT=${TIMING_ROOT:?Set TIMING_ROOT=<folder for repos/, ckpts/ and hf_deps/>}
PY=${MODEL_PY:?Set MODEL_PY=<python of the model environment>}
UV=${UV_BIN:-uv}
REPOS="$ROOT/repos"
CKPTS="$ROOT/ckpts"
DEPS="$ROOT/hf_deps"
TARGET=${1:-all}

mkdir -p "$REPOS" "$CKPTS" "$DEPS" "$ROOT/logs" "$ROOT/results" "$ROOT/cache/hf"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$DEPS${PYTHONPATH:+:$PYTHONPATH}"

clone_pin() {
  local name=$1 url=$2 commit=$3
  if [ ! -d "$REPOS/$name" ]; then
    echo "[stage] cloning $name ($url @ ${commit:0:10})"
    GIT_LFS_SKIP_SMUDGE=1 git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false clone --quiet "$url" "$REPOS/$name"
  fi
  GIT_LFS_SKIP_SMUDGE=1 git -C "$REPOS/$name" -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false checkout --quiet "$commit"
}

fetch_file() {
  local url=$1 dest=$2
  mkdir -p "$(dirname "$dest")"
  if [ ! -s "$dest" ]; then
    echo "[stage] downloading $(basename "$dest")"
    curl -fSL "$url" -o "$dest.tmp"
    mv "$dest.tmp" "$dest"
  fi
}

stage_deps() {
  echo "[stage] installing shared lightweight deps into $DEPS"
  "$UV" pip install --python "$PY" --target "$DEPS" --no-deps \
    "peft>=0.14.0" "accelerate>=1.2.0" "bitsandbytes>=0.45.0" "sentencepiece" "protobuf" \
    "gdown" "torchdiffeq" "matminer" "smact" "e3nn" "timm" "wandb" "lightning" "pytorch-lightning" \
    2>&1 | tail -n 15
}

stage_chemeleon2() {
  clone_pin chemeleon2 https://github.com/hspark1212/chemeleon2.git 918378075b6d1152167990db4ce5acbd2129ab6c
  local base="https://huggingface.co/hspark1212/chemeleon2-checkpoints/resolve/8147e29a0d42697f3af6dd24615b9f036891bde4/v0.0.1"
  fetch_file "$base/mp_20/vae/dng_m4owq4i5_v0.ckpt" "$CKPTS/chemeleon2/mp_20/vae/dng_m4owq4i5_v0.ckpt"
  fetch_file "$base/mp_20/ldm/ldm_rl_dng_xxq3a0mn.ckpt" "$CKPTS/chemeleon2/mp_20/ldm/ldm_rl_dng_xxq3a0mn.ckpt"
  fetch_file "$base/alex_mp_20/vae/dng_j1jgz9t0_v1.ckpt" "$CKPTS/chemeleon2/alex_mp_20/vae/dng_j1jgz9t0_v1.ckpt"
  fetch_file "$base/alex_mp_20/ldm/ldm_rl_dng_tuor5vgd.ckpt" "$CKPTS/chemeleon2/alex_mp_20/ldm/ldm_rl_dng_tuor5vgd.ckpt"
}

stage_adit() {
  clone_pin adit https://github.com/facebookresearch/all-atom-diffusion-transformer.git b9ce505f170597a7c8ca50d13ce8e15df21cf8c9
  local base="https://huggingface.co/chaitjo/all-atom-diffusion-transformer/resolve/49ee17be088855ffed4ab8145f194e7a3c8b8879"
  fetch_file "$base/vae.ckpt" "$CKPTS/adit/vae.ckpt"
  fetch_file "$base/ldm.ckpt" "$CKPTS/adit/ldm.ckpt"
}

stage_diffcsp() {
  clone_pin DiffCSP https://github.com/jiaor17/DiffCSP.git 7121d159826efa2ba9500bf299250d96da37f146
  mkdir -p "$CKPTS/diffcsp"
  [ -s "$CKPTS/diffcsp/hparams.yaml" ] || "$PY" -m gdown "1ATZmS3Yrp0C1pRdANyCWogdWapn3H5Hg" -O "$CKPTS/diffcsp/hparams.yaml"
  [ -s "$CKPTS/diffcsp/last.ckpt" ] || "$PY" -m gdown "1FF3nZ8TvkoE9zvAw0gypmahYT5u2kD0B" -O "$CKPTS/diffcsp/last.ckpt"
}

stage_diffcsp_pp() {
  clone_pin DiffCSP-PP https://github.com/jiaor17/DiffCSP-PP.git e82e7ffa7cb2a383bde69b067a343ca137d73e47
  mkdir -p "$CKPTS/diffcsp_pp/mp_gen" "$CKPTS/diffcsp_pp/mp_csp"
  [ -s "$CKPTS/diffcsp_pp/mp_gen/hparams.yaml" ] || "$PY" -m gdown "18EUqut_zcDx4OTVgNuUNvb7thkPrapmQ" -O "$CKPTS/diffcsp_pp/mp_gen/hparams.yaml"
  [ -s "$CKPTS/diffcsp_pp/mp_gen/last.ckpt" ] || "$PY" -m gdown "1uZlO-1-Ddpo7lLNDXKrLtp6WXnUS-nZy" -O "$CKPTS/diffcsp_pp/mp_gen/last.ckpt"
  [ -s "$CKPTS/diffcsp_pp/mp_csp/hparams.yaml" ] || "$PY" -m gdown "1Tcou2B--P8kPRHjxjoMC6QGkGggrvMXZ" -O "$CKPTS/diffcsp_pp/mp_csp/hparams.yaml"
  [ -s "$CKPTS/diffcsp_pp/mp_csp/last.ckpt" ] || "$PY" -m gdown "1XlV0kntXqkyVoU-wslGQVa28852v2Hpv" -O "$CKPTS/diffcsp_pp/mp_csp/last.ckpt"
}

stage_crystalite() {
  clone_pin crystalite https://github.com/joshrosie/crystalite.git 79b430d3b5655f39bfa952bf136b2b6b860f7f58
  fetch_file "https://huggingface.co/datasets/joshrosie/crystalite-datasets/resolve/3e88267c9b07a23a2b069bd94f29a351be858c21/best.pt" "$CKPTS/crystalite/best.pt"
}

stage_omatg() {
  clone_pin OMatG https://github.com/FERMat-ML/OMatG.git fcb9ba2c2cfd70505b0f142a5b3c44944d78e7f0
  local base="https://huggingface.co/OMatG/MP-20-DNG/resolve/6af2cc9a1fa569341fb7a08a542490868ab84867/EncDec-ODE-Gamma"
  fetch_file "$base/checkpoint.ckpt" "$CKPTS/omatg/checkpoint.ckpt"
  fetch_file "$base/train.yaml" "$CKPTS/omatg/train.yaml"
}

stage_zatom() {
  clone_pin zatom https://github.com/Zatom-AI/zatom.git 0d4676571d9958e1bc072fe57144451474d2e3ac
  fetch_file "https://zenodo.org/records/19766997/files/zatom_1_wd_joint_pretraining_paper_weights.ckpt" "$CKPTS/zatom/zatom_1_wd_joint_pretraining_paper_weights.ckpt"
}

stage_sgequidiff() {
  clone_pin sgequidiff https://github.com/rees-c/sgequidiff.git 2231031fdabbf6b372031f3f233f8638922fa91e
  mkdir -p "$CKPTS/sgequidiff"
  if [ -z "$(ls -A "$CKPTS/sgequidiff" 2>/dev/null)" ]; then
    "$PY" -m gdown --folder "https://drive.google.com/drive/folders/1HT3d7fzCb_KKJ_lbEUnzk6EjpgtCeipa" -O "$CKPTS/sgequidiff"
  fi
}

stage_miad() {
  clone_pin miad https://github.com/andrey-okhotin/miad.git 946a01cafeba7799f064654b82c4d4656b077e10
  mkdir -p "$CKPTS/miad"
  [ -s "$CKPTS/miad/miad_mp20_epoch8000.pt" ] || "$PY" -m gdown "1KyD6KzvjYFPfU8lutFyO_0b8EbeHSGqf" -O "$CKPTS/miad/miad_mp20_epoch8000.pt"
}

stage_sgfm() {
  clone_pin SGFM https://github.com/omri1348/SGFM.git b6f09d4c591513ce53c58accab238b1d24fcf4cb
  mkdir -p "$CKPTS/sgfm"
  if [ -z "$(ls -A "$CKPTS/sgfm" 2>/dev/null)" ]; then
    "$PY" -m gdown --folder "https://drive.google.com/drive/folders/1GTLyJ494tVMzMErjZKlHgmcXD7Yv9o_x" -O "$CKPTS/sgfm"
  fi
}

stage_wyformer() {
  clone_pin WyckoffTransformer https://github.com/SymmetryAdvantage/WyckoffTransformer.git d54050bf38454e99429f916f7f5723d4228af8fb
  stage_diffcsp_pp
}

stage_mattergen() {
  clone_pin mattergen https://github.com/microsoft/mattergen.git 92423660a8bd70e83679086e88f88596d484dc16
  local base="https://huggingface.co/microsoft/mattergen/resolve/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/mp_20_base"
  fetch_file "$base/checkpoints/last.ckpt" "$CKPTS/mattergen/mp_20_base/checkpoints/last.ckpt"
  fetch_file "$base/config.yaml" "$CKPTS/mattergen/mp_20_base/config.yaml"
}

stage_alm() {
  clone_pin alm https://github.com/learningmatter-mit/alm.git fb9faaae9dd4c815b8f85746ee92870abd0acca8
  if [ ! -d "$REPOS/mattergen_alm" ]; then
    clone_pin mattergen_alm https://github.com/microsoft/mattergen.git a245cf2b7538eea6d873e6430b0e30c56d26c60e
    git -C "$REPOS/mattergen_alm" apply "$REPOS/alm/external/mattergen_alm_steering.patch"
  fi
  ln -sfn "$REPOS/mattergen_alm" "$REPOS/alm/external/mattergen"
  local base_alm="https://huggingface.co/LearningMatter/AtomisticLanguageModels/resolve/2400b987372f50c2d61c3cc88a48cadda4e622b7/alm-gen"
  fetch_file "$base_alm/atoms_mapper.pt" "$CKPTS/alm/alm-gen/atoms_mapper.pt"
  fetch_file "$base_alm/projector_and_state.pt" "$CKPTS/alm/alm-gen/projector_and_state.pt"
  fetch_file "$base_alm/lora_adapter/adapter_config.json" "$CKPTS/alm/alm-gen/lora_adapter/adapter_config.json"
  fetch_file "$base_alm/lora_adapter/adapter_model.safetensors" "$CKPTS/alm/alm-gen/lora_adapter/adapter_model.safetensors"
  local base_mg="https://huggingface.co/microsoft/mattergen/resolve/5244495dd9a979ff71abc7548a0b14b9deb0069a/checkpoints/mattergen_base"
  fetch_file "$base_mg/checkpoints/last.ckpt" "$CKPTS/mattergen/mattergen_base/checkpoints/last.ckpt"
  fetch_file "$base_mg/config.yaml" "$CKPTS/mattergen/mattergen_base/config.yaml"
}

case "$TARGET" in
  all)
    stage_deps
    stage_chemeleon2
    stage_adit
    stage_diffcsp
    stage_diffcsp_pp
    stage_crystalite
    stage_omatg
    stage_zatom
    stage_sgequidiff
    stage_miad
    stage_sgfm
    stage_wyformer
    stage_mattergen
    stage_alm
    ;;
  deps) stage_deps ;;
  chemeleon2) stage_chemeleon2 ;;
  adit) stage_adit ;;
  diffcsp) stage_diffcsp ;;
  diffcsp_pp) stage_diffcsp_pp ;;
  crystalite) stage_crystalite ;;
  omatg) stage_omatg ;;
  zatom) stage_zatom ;;
  sgequidiff) stage_sgequidiff ;;
  miad) stage_miad ;;
  sgfm) stage_sgfm ;;
  wyformer) stage_wyformer ;;
  mattergen) stage_mattergen ;;
  alm) stage_alm ;;
  *) echo "Unknown target: $TARGET" >&2; exit 2 ;;
esac
echo "[stage] DONE target=$TARGET"
