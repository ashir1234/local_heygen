# Avatar Studio

Local, self-hosted HeyGen replacement: a text script + a source video + a voice sample → an MP4 of that person saying the script in their cloned voice, with lip-sync.

Runs entirely inside **WSL2 (Ubuntu 24.04)** on an RTX 4090. No paid or cloud APIs at generation time.

## Setup from scratch

1. **Windows:** recent NVIDIA driver (no CUDA toolkit needed in WSL; the driver exposes the GPU).
2. `wsl --install -d Ubuntu-24.04`, create a normal user (we use `studio`).
3. Inside WSL as root:
   ```bash
   apt-get install -y ffmpeg git git-lfs build-essential wget curl libgl1 libglib2.0-0 sox
   ```
4. As `studio`: install [Miniforge](https://github.com/conda-forge/miniforge) to `~/miniforge3`.
5. Optional but recommended: in `%UserProfile%\.wslconfig` set `memory=24GB` so long LatentSync jobs have headroom, then `wsl --shutdown`.
6. Clone this repo (or open it) at e.g. `/mnt/c/AI/local_heygen/avatar-studio`.
7. Create a throwaway CUDA check env once, then verify:
   ```bash
   source ~/miniforge3/etc/profile.d/conda.sh
   conda create -y -n torchcheck python=3.12
   conda activate torchcheck
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   bash scripts/check_env.sh   # must print ALL CHECKS PASSED
   ```
8. Install stages (several GB of weights; ask before any single download >20 GB):
   ```bash
   bash scripts/setup_all.sh
   # or step by step:
   bash scripts/setup_orchestrator.sh
   bash stages/tts/setup.sh all
   bash stages/lipsync/setup.sh all
   ```

The project can live on the Windows drive so the IDE sees it, but **model repos and weights** go to `~/avatar-studio-models` (WSL-native disk). `/mnt/c` is very slow for many small files. Change `paths.models` in `config.yaml` to move them.

## Adding an avatar

1. Put the clip in `assets/avatars/<name>/source.mp4` (mov/mkv/webm also fine), **or** use the UI **Add avatar** tab.
2. Create `assets/avatars/<name>/meta.yaml`:
   ```yaml
   display_name: Ashir
   owner: Ashir
   consent: true        # required — nothing runs without this
   created: 2026-12-16
   source: source.mp4   # optional if the file is named source.*
   ```
3. `~/miniforge3/envs/as-orch/bin/python -m orchestrator.avatar prepare <name>`

This writes `cache/video.mp4` (25 fps, shorter side ≤ 1080, audio stripped) and `cache/prep.yaml`. It fails if fewer than 90% of checked frames contain exactly one face. Re-running is instant unless the source or `avatar:` settings change (`--force` redoes it).

## Adding a voice

1. Put a sample in `assets/voices/<name>/sample.wav` (ogg/mp3/m4a also fine), **or** use the UI **Add voice** tab.
2. `meta.yaml` with `consent: true`, optional `transcript:` of the sample (improves Qwen3 cloning), and `sample: sample.wav`.

## Recording guide

**Source video (expressions come only from this clip):**
- 1–2 minutes, **look at the lens the whole time**, even front lighting, plain still background.
- Natural small head movement and blinks; **mouth closed** between sentences; **hands away from the face**.
- Slightly friendly, steady energy that matches how you want the videos to feel.
- Prefer **1080p** from the phone’s rear camera; send the original file (not a messaging-app compress).
- Lock exposure/focus. Only one person in frame.

**Voice sample:**
- 30–60 s of clean speech in a quiet room; voice-recorder app to **WAV**, not a WhatsApp note.
- Speak the way you want the clone to sound (energy and intonation are copied too).
- Hold the phone ~20 cm from the mouth. A known transcript of the sample helps Qwen3.

## One-command generate

```bash
# Inside WSL, from the avatar-studio directory:
~/miniforge3/envs/as-orch/bin/python -m orchestrator.cli run \
  --script script.txt --avatar ashir --voice ashir
# Fast draft (MuseTalk) instead of LatentSync:
... --lipsync-engine musetalk
# Resume a crashed job:
... --job-id 20261217-160000
```

Writes `jobs/<job_id>/{script.txt,chunks.txt,tts/,speech.wav,lipsync.mp4,final.mp4,log.txt}`.
Script is split by blank-line paragraphs so TTS keeps intonation across sentences.

| Engine | ~60 s script on a 4090 | Mouth quality |
|---|---|---|
| **LatentSync** (default) | ~10–12 min | Sharper |
| **MuseTalk** | closer to real time after first avatar prep | Softer |

Lips follow the speech; eyes / brows / mood still come from the looping source clip. Photo mode (InfiniteTalk) is not built yet.

## UI

```bash
# From PowerShell:
wsl -d Ubuntu-24.04 --cd /mnt/c/AI/local_heygen/avatar-studio -- \
  /home/studio/miniforge3/envs/as-orch/bin/python -m orchestrator.app

# Or from an Ubuntu shell:
~/miniforge3/envs/as-orch/bin/python -m orchestrator.app          # http://127.0.0.1:7860

# LAN + basic auth:
AVATAR_STUDIO_USER=studio AVATAR_STUDIO_PASSWORD='…' \
  ~/miniforge3/envs/as-orch/bin/python -m orchestrator.app --lan
```

If port 7860 is busy: `wsl -d Ubuntu-24.04 -- bash -c 'fuser -k 7860/tcp'`.

## Smoke test

```bash
bash scripts/smoke_test.sh
# Optional: SMOKE_ENGINE=latentsync bash scripts/smoke_test.sh
```

Runs a ~10 s job (MuseTalk by default), checks consent refusal, H.264/AAC, loudness near −16 LUFS, and `+faststart`. Prints `SMOKE PASS` or exits non-zero.

## Stages (manual)

### TTS

```bash
bash stages/tts/setup.sh [qwen3|indextts2|all]
~/miniforge3/envs/as-tts/bin/python stages/tts/run.py --engine qwen3 --language English \
  --text "Hello there." --voice assets/voices/ashir --out out.wav
```

Qwen3 reference audio is cut at the last pause before `tts.max_ref_seconds` (default 25). Empty `transcript:` → faster-whisper auto-transcript (ICL mode), cached per sample hash.

Languages: Qwen3 zh/en/ja/ko/de/fr/ru/pt/es/it; IndexTTS-2 en/zh. Neither supports Urdu/Hindi yet.

### Lip-sync

```bash
bash stages/lipsync/setup.sh [musetalk|latentsync|all]
~/miniforge3/envs/as-latentsync/bin/python stages/lipsync/run.py --video assets/avatars/ashir \
  --audio speech.wav --out lipsync.mp4 --engine latentsync
```

Long LatentSync jobs are split into ~25 s segments (cut at pauses) so VRAM stays on the card.

### Final encode

```bash
~/miniforge3/envs/as-orch/bin/python -m orchestrator.mux \
  --video lipsync.mp4 --audio speech.wav --out final.mp4
```

Two-pass loudnorm to −16 LUFS, AAC 192k / 48 kHz, `+faststart`. Already-H.264 video is stream-copied.

Face restore (CodeFormer / GFPGAN) is **not** installed — see `LICENSES.md`.

## Licenses

See [`LICENSES.md`](LICENSES.md). Notable flags:
- **MuseTalk** — commercial use unclear (HDTF training data).
- **LatentSync** — OpenRAIL++ weights OK with restrictions; its InsightFace `buffalo_l` detector is **non-commercial research only**.
- **CodeFormer** — non-commercial; not installed.

Only use faces and voices of people who have given consent (`consent: true` in `meta.yaml`).

## Troubleshooting

- **PowerShell can’t run `~/miniforge3/...`**: that path is WSL-only. Prefix with `wsl -d Ubuntu-24.04 --cd /mnt/c/AI/local_heygen/avatar-studio --`, or open an Ubuntu shell first.
- **`OSError: Cannot find empty port in range: 7860-7860`**: another Gradio is already bound; open http://127.0.0.1:7860 or `fuser -k 7860/tcp`.
- **`$'\r': command not found` / `set: -: invalid option`**: CRLF line endings. `.gitattributes` forces LF on checkout; for a local edit run `sed -i 's/\r$//' <file>`.
- **Calling WSL from PowerShell**: nested `"` quotes get mangled; put multi-step logic in a `.sh` file. ffmpeg’s `-c:a` / `-c:v` also get mangled through `wsl` — use `-acodec` / `-vcodec` or a WSL shell.
- **flash-attn**: not installed. Building needs `CUDA_HOME`; the prebuilt wheel was *slower* than `sdpa` on this 4090.
- **faster-whisper `metadata_errors`**: PyAV 19.x incompatibility; TTS decodes via ffmpeg → numpy instead.
- **Editing a `.sh` while it runs**: bash reads scripts incrementally and can hit a syntax error at the end; re-run.
- **IndexTTS-2 first “load” ~7 min**: downloads helpers into `~/.cache/huggingface`; later ~20 s.
- **`Failed to build 'chumpy'`**: install with `--no-build-isolation` (done in `stages/lipsync/setup.sh`).
- **`No module named 'pkg_resources'`**: pin `setuptools<81` (`pip install setuptools==80.9.0`).
- **`gdown: unrecognized arguments: --id`**: gdown 5+ wants the file id as a plain argument.
- **MuseTalk S3FD timeout**: `adrianbulat.com` often unreachable; setup pre-seeds the weights from Hugging Face and checks SHA-256.
- **`mediapipe==0.10.11` missing**: skipped; LatentSync inference does not need it.
- **LatentSync used to crawl on long clips**: whole-clip VRAM spill; now segmented at ~25 s.
