#!/usr/bin/env bash
# Creates the orchestrator env (as-orch) and downloads the YuNet face detector used for avatar checks.
set -euo pipefail
cd "$(dirname "$0")/.."

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
MODELS="${MODELS:-$HOME/avatar-studio-models}"
YUNET_COMMIT="48b10fa505aeb51fbd127fc60a5c660040e823b7"
YUNET_FILE="face_detection_yunet_2026may.onnx"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
if conda env list | grep -q "^as-orch "; then
  conda env update -n as-orch -f orchestrator/environment.yml --prune
else
  conda env create -f orchestrator/environment.yml
fi

mkdir -p "$MODELS/yunet"
if [ ! -s "$MODELS/yunet/$YUNET_FILE" ]; then
  # opencv_zoo stores models in Git LFS; media.githubusercontent.com serves the real file.
  curl -fL -o "$MODELS/yunet/$YUNET_FILE" \
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/$YUNET_COMMIT/models/face_detection_yunet/$YUNET_FILE"
fi
echo "Orchestrator setup done."
