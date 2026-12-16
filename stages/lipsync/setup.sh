#!/usr/bin/env bash
# Installs lip-sync engines, each in its own environment:
#   musetalk   -> conda env "as-musetalk" + repo/weights in $MODELS/MuseTalk
#   latentsync -> conda env "as-latentsync" + repo/weights in $MODELS/LatentSync
# Usage: bash stages/lipsync/setup.sh [musetalk|latentsync|all]
set -euo pipefail
cd "$(dirname "$0")"

WHICH="${1:-musetalk}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
MODELS="${MODELS:-$HOME/avatar-studio-models}"

MUSETALK_COMMIT="c7513c27150a86d8c11222a5058940269fd06196"
LATENTSYNC_COMMIT="a229c3948406bc2cf6eaf4873e662e70c6a04746"
LATENTSYNC_WEIGHTS_REV="c42c7e6c8e9c213626389fa7d9a3c444b8536353"   # ByteDance/LatentSync-1.6

source "$CONDA_ROOT/etc/profile.d/conda.sh"
mkdir -p "$MODELS"

setup_musetalk() {
  local PY="$CONDA_ROOT/envs/as-musetalk/bin/python"
  echo "== MuseTalk: repo @ $MUSETALK_COMMIT =="
  if [ ! -d "$MODELS/MuseTalk/.git" ]; then
    git clone https://github.com/TMElyralab/MuseTalk.git "$MODELS/MuseTalk"
  fi
  git -C "$MODELS/MuseTalk" fetch -q origin
  git -C "$MODELS/MuseTalk" checkout -q "$MUSETALK_COMMIT"

  echo "== MuseTalk: conda env as-musetalk =="
  if conda env list | grep -q "^as-musetalk "; then
    conda env update -n as-musetalk -f environment.yml
  else
    conda env create -f environment.yml
  fi
  "$PY" -m pip install -r "$MODELS/MuseTalk/requirements.txt"
  # Official README uses `mim install`; these are the same prebuilt OpenMMLab wheels, pinned.
  "$PY" -m pip install mmengine==0.10.7
  "$PY" -m pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
  # chumpy (an mmpose dependency) imports pip in its setup.py, which fails inside pip's isolated build env.
  "$PY" -m pip install --no-build-isolation chumpy==0.70
  "$PY" -m pip install mmdet==3.1.0 mmpose==1.1.0

  echo "== MuseTalk: weights (v1.5 only; ~4.5 GB) =="
  local W="$MODELS/MuseTalk/models"
  local HF="$CONDA_ROOT/envs/as-musetalk/bin/huggingface-cli"
  mkdir -p "$W/musetalkV15" "$W/sd-vae" "$W/whisper" "$W/dwpose" "$W/face-parse-bisent"
  "$HF" download TMElyralab/MuseTalk --local-dir "$W" --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
  "$HF" download stabilityai/sd-vae-ft-mse --local-dir "$W/sd-vae" --include "config.json" "diffusion_pytorch_model.bin"
  "$HF" download openai/whisper-tiny --local-dir "$W/whisper" --include "config.json" "pytorch_model.bin" "preprocessor_config.json"
  "$HF" download yzd-v/DWPose --local-dir "$W/dwpose" --include "dw-ll_ucoco_384.pth"
  if [ ! -s "$W/face-parse-bisent/79999_iter.pth" ]; then
    "$CONDA_ROOT/envs/as-musetalk/bin/gdown" 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O "$W/face-parse-bisent/79999_iter.pth"
  fi
  if [ ! -s "$W/face-parse-bisent/resnet18-5c106cde.pth" ]; then
    curl -fL https://download.pytorch.org/models/resnet18-5c106cde.pth -o "$W/face-parse-bisent/resnet18-5c106cde.pth"
  fi
  # S3FD face detector: MuseTalk fetches it at runtime from adrianbulat.com, which often times out.
  # Pre-seed torch's cache from a Hugging Face mirror and verify the SHA-256 (its prefix is in the official filename).
  local S3FD="$HOME/.cache/torch/hub/checkpoints/s3fd-619a316812.pth"
  if [ ! -s "$S3FD" ]; then
    mkdir -p "$(dirname "$S3FD")"
    curl -fL https://huggingface.co/camenduru/facexlib/resolve/main/s3fd-619a316812.pth -o "$S3FD"
  fi
  echo "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543  $S3FD" | sha256sum -c -
}

setup_latentsync() {
  local PY="$CONDA_ROOT/envs/as-latentsync/bin/python"
  local REPO="$MODELS/LatentSync"
  echo "== LatentSync: repo @ $LATENTSYNC_COMMIT =="
  if [ ! -d "$REPO/.git" ]; then
    git clone https://github.com/bytedance/LatentSync.git "$REPO"
  fi
  git -C "$REPO" fetch -q origin
  git -C "$REPO" checkout -q "$LATENTSYNC_COMMIT"

  echo "== LatentSync: conda env as-latentsync =="
  if conda env list | grep -q "^as-latentsync "; then
    conda env update -n as-latentsync -f environment-latentsync.yml
  else
    conda env create -f environment-latentsync.yml
  fi
  # mediapipe==0.10.11 is no longer on PyPI; LatentSync only uses it for training-data preprocessing and eval.
  grep -v '^mediapipe' "$REPO/requirements.txt" > /tmp/latentsync-requirements.txt
  "$PY" -m pip install -r /tmp/latentsync-requirements.txt
  "$PY" -m pip install pyyaml

  echo "== LatentSync: weights (1.6, ~5.2 GB) =="
  local HF="$CONDA_ROOT/envs/as-latentsync/bin/huggingface-cli"
  "$HF" download ByteDance/LatentSync-1.6 whisper/tiny.pt latentsync_unet.pt \
    --revision "$LATENTSYNC_WEIGHTS_REV" --local-dir "$REPO/checkpoints"
  "$HF" download stabilityai/sd-vae-ft-mse config.json diffusion_pytorch_model.safetensors
  # InsightFace face detector (buffalo_l): otherwise downloaded on the first lip-sync run.
  (cd "$REPO" && "$PY" -c 'from insightface.app import FaceAnalysis; FaceAnalysis(allowed_modules=["detection", "landmark_2d_106"], root="checkpoints/auxiliary", providers=["CPUExecutionProvider"])')
}

case "$WHICH" in
  musetalk) setup_musetalk ;;
  latentsync) setup_latentsync ;;
  all) setup_musetalk; setup_latentsync ;;
  *) echo "usage: $0 [musetalk|latentsync|all]"; exit 2 ;;
esac
echo "Lip-sync setup done ($WHICH)."
