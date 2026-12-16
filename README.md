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

`--voice` takes a voice folder or an audio file inside one; any format ffmpeg reads works (ogg, mp3, m4a, wav).
The stage refuses to run unless that folder's `meta.yaml` says `consent: true`. If `meta.yaml` has a `transcript`
of the sample, Qwen3-TTS uses it for better cloning; otherwise it falls back to speaker-embedding-only cloning.

Languages: Qwen3-TTS supports zh/en/ja/ko/de/fr/ru/pt/es/it; IndexTTS-2 only en/zh. Neither supports Urdu/Hindi.

## Troubleshooting

- **flash-attn install fails with `CUDA_HOME environment variable is not set`**: building from PyPI needs a full
  CUDA toolkit. `setup.sh` installs the official prebuilt wheel from the flash-attention GitHub release instead.
  Note: on this machine flash-attn made Qwen3-TTS *slower* (RTF 2.0 vs 1.5), so `tts.qwen3_attention` defaults to `sdpa`.
- **`syntax error near unexpected token` at the end of a setup script that was running**: bash reads scripts
  incrementally; editing a `.sh` file while it runs corrupts that run. Re-run it.
- **IndexTTS-2 first run takes ~7 minutes to "load"**: it downloads helper models (w2v-BERT, BigVGAN, etc.) into
  `~/.cache/huggingface` on first use. Later loads take ~20 s.
- **Calling WSL from PowerShell**: PowerShell rewrites nested `"` quotes inside `wsl ... bash -c '...'`. Put
  multi-step logic in a `.sh` file and call that.

- **`$'\r': command not found` / `set: -: invalid option` when running a `.sh` file**: the file has Windows
  CRLF line endings. `.gitattributes` forces LF on checkout; for files edited on Windows run `sed -i 's/\r$//' <file>`.
- **`Failed to initialize NumPy` warning in `check_env.sh`**: harmless; the `torchcheck` env only contains torch.
