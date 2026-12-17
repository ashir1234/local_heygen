# Avatar Studio

Local, self-hosted replacement for HeyGen: script + source video + voice sample -> lip-synced MP4.
Everything runs inside WSL2 (Ubuntu 24.04) on an RTX 4090. Full docs are written in Phase 8.

## Setup from scratch (so far)

1. Windows: recent NVIDIA driver (no CUDA toolkit needed inside WSL; the driver exposes the GPU).
2. `wsl --install -d Ubuntu-24.04`, create a normal user (we use `studio`).
3. Inside WSL (as root): `apt-get install -y ffmpeg git git-lfs build-essential wget curl libgl1 libglib2.0-0 sox`
4. As `studio`: install [Miniforge](https://github.com/conda-forge/miniforge) to `~/miniforge3`.
5. `bash scripts/check_env.sh` must print `ALL CHECKS PASSED`.

The project lives on the Windows drive (`/mnt/c/AI/local_heygen/avatar-studio`) so it is visible in the IDE,
but model repos and weights go to `~/avatar-studio-models` (WSL-native disk; `/mnt/c` is very slow for many small files).
Change `paths.models` in `config.yaml` to move them.

Orchestrator env (no torch) + YuNet face detector: `bash scripts/setup_orchestrator.sh`.

## Adding an avatar

1. Put the clip in `assets/avatars/<name>/source.mp4` (mov/mkv/webm also fine).
2. Create `assets/avatars/<name>/meta.yaml`:
   ```yaml
   display_name: Ashir
   owner: Ashir
   consent: true        # the person agreed to be used as an avatar; nothing runs without this
   created: 2026-12-16
   ```
3. `~/miniforge3/envs/as-orch/bin/python -m orchestrator.avatar prepare <name>`

This writes `cache/video.mp4` (25 fps, shorter side capped at 1080, audio stripped) and `cache/prep.yaml` with
face-detection stats. It fails if fewer than 90% of checked frames contain exactly one face, and lists the problem
timestamps. Re-running is instant unless the source or the `avatar:` settings in `config.yaml` change (`--force` redoes it).

## Recording guide

**Source video:** 1 to 2 minutes, facing the camera, even front lighting, plain background, natural small head
movements, mouth closed between sentences, no hands near the face, 1080p (phone landscape or portrait both work).
Only one person in frame. Lock exposure/focus on the phone if possible.

**Voice sample:** 30 to 60 seconds of clean speech, quiet room, no music, one speaker, normal speaking pace.
Use a voice-recorder app rather than a messaging voice note (those are heavily compressed).

## Stages

### TTS (`stages/tts`)

Setup: `bash stages/tts/setup.sh [qwen3|indextts2|all]`. Qwen3-TTS gets the conda env `as-tts`; IndexTTS-2 uses
its own uv venv at `~/avatar-studio-models/index-tts/.venv` (its official install method).

```bash
# Qwen3-TTS (default engine)
~/miniforge3/envs/as-tts/bin/python stages/tts/run.py --engine qwen3 --language English \
  --text "Hello there." --voice assets/voices/ashir --out out.wav
# IndexTTS-2 (fallback)
~/avatar-studio-models/index-tts/.venv/bin/python stages/tts/run.py --engine indextts2 \
  --text "Hello there." --voice assets/voices/ashir --out out.wav
```

Batch mode (what the orchestrator uses; loads the model and builds the voice prompt once):

```bash
~/miniforge3/envs/as-tts/bin/python stages/tts/run.py --chunks-file chunks.txt --voice assets/voices/ashir --out-dir chunks/
# -> chunks/chunk_000.wav, chunk_001.wav, ...  (one line of chunks.txt per chunk)
```

`--voice` takes a voice folder or an audio file inside one; any format ffmpeg reads works (ogg, mp3, m4a, wav).
The stage refuses to run unless that folder's `meta.yaml` says `consent: true`.

Qwen3-TTS clones best in ICL mode, which needs a transcript of the sample. Order: `--ref-text`, then
`meta.yaml: transcript`, then an automatic faster-whisper transcript of the trimmed sample, cached in
`assets/voices/<name>/transcript_cache.txt` (keyed by sample hash + `max_ref_seconds`, so it runs once).
Whisper is freed before the TTS model loads. If the auto transcript is wrong, put the correct text in `meta.yaml`.
The log line `[tts] clone mode: ...` says which mode was used.

Languages: Qwen3-TTS supports zh/en/ja/ko/de/fr/ru/pt/es/it; IndexTTS-2 only en/zh. Neither supports Urdu/Hindi.

### Lip-sync (`stages/lipsync`)

Setup: `bash stages/lipsync/setup.sh [musetalk|latentsync|all]`. Each engine gets its own conda env
(`as-musetalk`: torch 2.0.1/cu118 + mmcv/mmpose; `as-latentsync`: torch 2.5.1/cu121) with repo and weights in
`~/avatar-studio-models/`. Run `run.py` with the python of the engine you pick (`lipsync.python` in `config.yaml`):

```bash
# LatentSync 1.6 (default; sharper mouth, ~10x real time)
~/miniforge3/envs/as-latentsync/bin/python stages/lipsync/run.py --video assets/avatars/ashir \
  --audio speech.wav --out lipsync.mp4 --engine latentsync
# MuseTalk v1.5 (fast draft; softer mouth, ~1x real time once the avatar is cached)
~/miniforge3/envs/as-musetalk/bin/python stages/lipsync/run.py --video assets/avatars/ashir \
  --audio speech.wav --out lipsync.mp4 --engine musetalk
```

`--video` is a prepared avatar folder (it uses `cache/video.mp4`); consent in its `meta.yaml` is required.
If the speech is longer than the clip, frames are ping-pong looped (forward, backward, forward, ...) so there is
no jump cut. The output is H.264 + AAC with the original speech audio.

MuseTalk does a one-time per-avatar preparation (face boxes, blend masks, VAE latents for every frame) and caches
it in `assets/avatars/<name>/cache/musetalk/`. LatentSync processes long speech in ~25 s segments (cut at pauses)
so it stays within the 24 GB card; unfinished segments are kept and skipped on resume.

### Orchestrator (`orchestrator/cli.py`)

One command from script to finished video (avatar prep → paragraph TTS → lip-sync → loudness/mux):

```bash
~/miniforge3/envs/as-orch/bin/python -m orchestrator.cli run \
  --script script.txt --avatar ashir --voice ashir
# Resume a crashed or interrupted job (same folder; finished steps are skipped):
~/miniforge3/envs/as-orch/bin/python -m orchestrator.cli run \
  --script script.txt --avatar ashir --voice ashir --job-id 20261217-160000
# Fast draft instead of LatentSync:
... --lipsync-engine musetalk
```

Writes `jobs/<job_id>/{script.txt,chunks.txt,tts/,speech.wav,lipsync.mp4,final.mp4,log.txt,params.yaml}`.
The script is split by blank-line paragraphs (see `orchestrator.max_chunk_chars`) so TTS keeps intonation across
sentences. With LatentSync, a 60 s script takes roughly 10–12 minutes on the 4090; MuseTalk is much closer to
real time. Expectation: lips match the speech; eyes/brows/mood still come from the looping source clip.

### UI (`orchestrator/app.py`)

```bash
~/miniforge3/envs/as-orch/bin/python -m orchestrator.app          # http://127.0.0.1:7860
# LAN access (requires a username/password):
AVATAR_STUDIO_USER=studio AVATAR_STUDIO_PASSWORD='…' \
  ~/miniforge3/envs/as-orch/bin/python -m orchestrator.app --lan
```

Tabs: Generate (script, avatar, voice, engine, live log, video, job history), Add avatar, Add voice.
Consent checkboxes on the add forms are mandatory. Face restore is not offered (licensing).

### Final encode (`orchestrator/mux.py`)

```bash
~/miniforge3/envs/as-orch/bin/python -m orchestrator.mux --video lipsync.mp4 --audio speech.wav --out final.mp4
```

Normalizes the speech to -16 LUFS (two-pass EBU R128 `loudnorm`, true peak -1.5 dB), encodes AAC 192k / 48 kHz,
and writes the MP4 with `+faststart`. H.264 video from the lip-sync stage is stream-copied (no second generation
loss); other codecs are encoded with libx264 (`mux.preset`, `mux.crf`). `--audio` defaults to the video's own track.

Face restore (CodeFormer/GFPGAN) is not built: CodeFormer is non-commercial only and GFPGAN's weights are unclear
(see `LICENSES.md`).

## Troubleshooting

- **flash-attn**: not installed. Building it from PyPI fails with `CUDA_HOME environment variable is not set`
  (needs a full CUDA toolkit), and with the official prebuilt wheel it made Qwen3-TTS *slower* on the 4090
  (RTF 2.0 vs 1.6 with `sdpa`).
- **faster-whisper: `TypeError: open() got an unexpected keyword argument 'metadata_errors'`**: faster-whisper 1.2.1's
  PyAV decoder is incompatible with PyAV 19.x. `run.py` decodes audio with ffmpeg and passes a numpy array instead.
- **`syntax error near unexpected token` at the end of a setup script that was running**: bash reads scripts
  incrementally; editing a `.sh` file while it runs corrupts that run. Re-run it.
- **IndexTTS-2 first run takes ~7 minutes to "load"**: it downloads helper models (w2v-BERT, BigVGAN, etc.) into
  `~/.cache/huggingface` on first use. Later loads take ~20 s.
- **Calling WSL from PowerShell**: PowerShell rewrites nested `"` quotes inside `wsl ... bash -c '...'`. Put
  multi-step logic in a `.sh` file and call that. It also mangles ffmpeg's `-c:a` / `-c:v` when passed through
  `wsl` (`Unable to choose an output format for 'pcm_s16le'`); use `-acodec` / `-vcodec` or run from a WSL shell.

- **`$'\r': command not found` / `set: -: invalid option` when running a `.sh` file**: the file has Windows
  CRLF line endings. `.gitattributes` forces LF on checkout; for files edited on Windows run `sed -i 's/\r$//' <file>`.
- **`Failed to initialize NumPy` warning in `check_env.sh`**: harmless; the `torchcheck` env only contains torch.
- **`Failed to build 'chumpy'` / `No module named 'pip'` (MuseTalk setup)**: chumpy (an mmpose dependency) imports
  pip in its `setup.py`, which is missing inside pip's isolated build env. `setup.sh` installs it with
  `--no-build-isolation` first.
- **`No module named 'pkg_resources'` from mmengine/mmpose**: setuptools 81+ removed `pkg_resources`.
  `environment.yml` pins `setuptools<81`; in an existing env: `pip install setuptools==80.9.0`.
- **`gdown: error: unrecognized arguments: --id`**: gdown 5+ dropped `--id`; pass the file id as a plain argument.
- **MuseTalk hangs then `URLError: Connection timed out` on first run**: its S3FD face detector downloads from
  adrianbulat.com, which is often unreachable. `setup.sh` pre-seeds `~/.cache/torch/hub/checkpoints/s3fd-619a316812.pth`
  from a Hugging Face mirror and checks the SHA-256.
- **`no file named diffusion_pytorch_model.safetensors found in directory models/sd-vae`** (MuseTalk): harmless,
  diffusers falls back to the `.bin` file.
- **`No matching distribution found for mediapipe==0.10.11`** (LatentSync setup): that version was removed from
  PyPI. Only LatentSync's training-data preprocessing and eval use mediapipe, so `setup.sh` skips it.
- **LatentSync used to get ~3x slower on long clips**: it keeps every frame on the GPU and spilled past 24 GB into
  system RAM. `run.py` now splits speech into ~25 s segments (cut at pauses) and continues the ping-pong avatar
  loop across them, so a 40–60 s job stays at ~10x real time.
