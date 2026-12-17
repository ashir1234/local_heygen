#!/usr/bin/env bash
# Install everything Avatar Studio needs (run inside WSL as the studio user).
# Heavy: TTS + lip-sync weight downloads are several GB. Ask before anything >20 GB total.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1/4 environment check ==="
bash scripts/check_env.sh

echo "=== 2/4 orchestrator + YuNet ==="
bash scripts/setup_orchestrator.sh

echo "=== 3/4 TTS (Qwen3 + IndexTTS-2) ==="
bash stages/tts/setup.sh all

echo "=== 4/4 lip-sync (MuseTalk + LatentSync) ==="
bash stages/lipsync/setup.sh all

echo
echo "Setup done. Next:"
echo "  1. Add an avatar and a voice under assets/ (consent: true in meta.yaml)."
echo "  2. bash scripts/smoke_test.sh"
echo "  3. ~/miniforge3/envs/as-orch/bin/python -m orchestrator.app"
