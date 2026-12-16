#!/usr/bin/env bash
# Installs both TTS engines, each in its own environment:
#   qwen3     -> conda env "as-tts"                  (stages/tts/environment.yml)
#   indextts2 -> uv venv in $MODELS/index-tts/.venv  (the repo's own pinned lockfile)
# Usage: bash stages/tts/setup.sh [qwen3|indextts2|all]
set -euo pipefail
cd "$(dirname "$0")"

WHICH="${1:-all}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
MODELS="${MODELS:-$HOME/avatar-studio-models}"

QWEN_REPO="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN_REV="fd4b254389122332181a7c3db7f27e918eec64e3"
INDEX_COMMIT="d9e41aac89fd00b3d71497fddb287b7f24613712"
INDEX_HF_REV="740dcaff396282ffb241903d150ac011cd4b1ede"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
mkdir -p "$MODELS"

setup_qwen3() {
  echo "== Qwen3-TTS: conda env as-tts =="
  if conda env list | grep -q "^as-tts "; then
    conda env update -n as-tts -f environment.yml --prune
  else
    conda env create -f environment.yml
  fi
  # Prebuilt wheel: building flash-attn from PyPI needs a full CUDA toolkit (CUDA_HOME).
  echo "== Qwen3-TTS: flash-attn (prebuilt wheel for torch 2.8 / cu12 / py312) =="
  "$CONDA_ROOT/envs/as-tts/bin/pip" install -q \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
  echo "== Qwen3-TTS: weights ($QWEN_REPO @ $QWEN_REV, ~4.5 GB) =="
  "$CONDA_ROOT/envs/as-tts/bin/hf" download "$QWEN_REPO" --revision "$QWEN_REV" \
    --local-dir "$MODELS/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base"
}

setup_indextts2() {
  echo "== IndexTTS-2: uv =="
  if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"

  echo "== IndexTTS-2: repo @ $INDEX_COMMIT =="
  if [ ! -d "$MODELS/index-tts/.git" ]; then
    git clone https://github.com/index-tts/index-tts.git "$MODELS/index-tts"
  fi
  cd "$MODELS/index-tts"
  git fetch -q origin && git checkout -q "$INDEX_COMMIT"
  # DeepSpeed is skipped (optional, often slower, hard to build).
  uv sync --extra webui

  echo "== IndexTTS-2: weights (~5.9 GB) =="
  uv run hf download IndexTeam/IndexTTS-2 --revision "$INDEX_HF_REV" --local-dir checkpoints_2
  cd - >/dev/null
}

case "$WHICH" in
  qwen3) setup_qwen3 ;;
  indextts2) setup_indextts2 ;;
  all) setup_qwen3; setup_indextts2 ;;
  *) echo "usage: $0 [qwen3|indextts2|all]"; exit 2 ;;
esac
echo "TTS setup done ($WHICH)."
