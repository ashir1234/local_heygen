#!/usr/bin/env bash
# End-to-end smoke test: ~10 s video via the orchestrator. Fails loudly on any broken stage.
# Usage (from the avatar-studio root, inside WSL):
#   bash scripts/smoke_test.sh
#   SMOKE_ENGINE=latentsync bash scripts/smoke_test.sh   # slower quality path
#   SMOKE_AVATAR=ashir SMOKE_VOICE=ashir bash scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."

ORCH="${ORCH:-$HOME/miniforge3/envs/as-orch/bin/python}"
ENGINE="${SMOKE_ENGINE:-musetalk}"
AVATAR="${SMOKE_AVATAR:-ashir}"
VOICE="${SMOKE_VOICE:-ashir}"
JOB_ID="smoke_$(date +%Y%m%d_%H%M%S)"
SCRIPT="jobs/${JOB_ID}_script.txt"

fail() { echo "SMOKE FAIL: $*" >&2; exit 1; }
need() { [ -x "$1" ] || fail "missing executable: $1"; }

echo "== smoke: prerequisites =="
need "$ORCH"
need "$HOME/miniforge3/envs/as-tts/bin/python"
need "$HOME/miniforge3/envs/as-${ENGINE}/bin/python"
command -v ffmpeg >/dev/null || fail "ffmpeg not on PATH"
command -v ffprobe >/dev/null || fail "ffprobe not on PATH"
[ -f "assets/avatars/${AVATAR}/meta.yaml" ] || fail "avatar '$AVATAR' not found"
[ -f "assets/voices/${VOICE}/meta.yaml" ] || fail "voice '$VOICE' not found"
grep -q 'consent: true' "assets/avatars/${AVATAR}/meta.yaml" || fail "avatar '$AVATAR' has no consent: true"
grep -q 'consent: true' "assets/voices/${VOICE}/meta.yaml" || fail "voice '$VOICE' has no consent: true"

echo "== smoke: consent refusal =="
TMP=$(mktemp -d)
mkdir -p "$TMP/assets/voices/_noconsent"
cp "assets/voices/${VOICE}/"* "$TMP/assets/voices/_noconsent/" 2>/dev/null || true
# Use a tiny wav from the real voice so the stage gets past file checks.
SAMPLE=$(find "assets/voices/${VOICE}" -maxdepth 1 -type f \( -name '*.wav' -o -name '*.ogg' -o -name '*.mp3' \) | head -1)
[ -n "$SAMPLE" ] || fail "no sample audio in voice '$VOICE'"
cp "$SAMPLE" "$TMP/assets/voices/_noconsent/sample.wav"
printf 'display_name: No\nowner: No\nconsent: false\ncreated: 2026-01-01\nsample: sample.wav\n' \
  > "$TMP/assets/voices/_noconsent/meta.yaml"
if "$HOME/miniforge3/envs/as-tts/bin/python" stages/tts/run.py --engine qwen3 --text "hi" \
     --voice "$TMP/assets/voices/_noconsent" --out "$TMP/out.wav" 2>"$TMP/err"; then
  rm -rf "$TMP"
  fail "TTS should refuse consent: false"
fi
grep -qi consent "$TMP/err" || { cat "$TMP/err"; rm -rf "$TMP"; fail "TTS refused but did not mention consent"; }
rm -rf "$TMP"
echo "consent refusal: ok"

echo "== smoke: ~10 s end-to-end (engine=$ENGINE, avatar=$AVATAR, voice=$VOICE) =="
mkdir -p jobs
cat > "$SCRIPT" <<'EOF'
Thanks for running the Avatar Studio smoke test. If you can hear this, the pipeline is working.
EOF

"$ORCH" -m orchestrator.cli run --script "$SCRIPT" --avatar "$AVATAR" --voice "$VOICE" \
  --job-id "$JOB_ID" --lipsync-engine "$ENGINE"
FINAL="jobs/${JOB_ID}/final.mp4"
[ -f "$FINAL" ] || fail "missing $FINAL"

echo "== smoke: validate $FINAL =="
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$FINAL")
# awk for float compare (bash can't)
python3 - "$DUR" <<'PY' || fail "duration check"
import sys
d=float(sys.argv[1])
assert 5.0 <= d <= 30.0, d
print(f"duration {d:.1f}s: ok")
PY
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 "$FINAL" | grep -qx h264 \
  || fail "video is not h264"
ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$FINAL" | grep -qx aac \
  || fail "audio is not aac"
# Integrated loudness near -16 LUFS (allow a little drift from short clips)
I=$(ffmpeg -hide_banner -nostats -i "$FINAL" -af ebur128 -f null - 2>&1 | awk '/^[[:space:]]*I:/{print $2; exit}')
python3 - "$I" <<'PY' || fail "loudness check"
import sys
i=float(sys.argv[1])
assert -20.0 <= i <= -12.0, i
print(f"loudness {i:.1f} LUFS: ok")
PY
python3 - "$FINAL" <<'PY' || fail "faststart check"
import sys
d=open(sys.argv[1],"rb").read()
assert d.find(b"moov") < d.find(b"mdat"), "moov not before mdat"
print("faststart: ok")
PY

rm -f "$SCRIPT"
echo "SMOKE PASS: $FINAL"
