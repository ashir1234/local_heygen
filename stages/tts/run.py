"""TTS stage: text chunk(s) + a voice sample -> WAV(s) in that voice.

Run with the python of the engine's env:
  qwen3:     ~/miniforge3/envs/as-tts/bin/python stages/tts/run.py --engine qwen3 ...
  indextts2: ~/avatar-studio-models/index-tts/.venv/bin/python stages/tts/run.py --engine indextts2 ...

Single chunk:
  python stages/tts/run.py --text "Hello there." --voice assets/voices/ashir --out out.wav
Batch (one chunk per line, model loaded once):
  python stages/tts/run.py --chunks-file chunks.txt --voice assets/voices/ashir --out-dir chunks/
  -> chunks/chunk_000.wav, chunk_001.wav, ...
"""
import argparse
import gc
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
AUDIO_EXTS = (".wav", ".ogg", ".mp3", ".m4a", ".flac", ".opus", ".webm", ".aac")
WHISPER_LANG = {"English": "en", "Chinese": "zh", "Japanese": "ja", "Korean": "ko", "German": "de",
                "French": "fr", "Russian": "ru", "Portuguese": "pt", "Spanish": "es", "Italian": "it"}


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    return cfg.get("paths", {}), cfg.get("tts", {})


def resolve_voice(voice):
    """Accepts a voice folder or an audio file. Returns (audio_path, meta dict or None)."""
    p = Path(voice)
    if p.is_dir():
        meta_path = p / "meta.yaml"
        meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else None
        sample = p / meta["sample"] if meta and meta.get("sample") else None
        if sample is None:
            sample = next((f for f in sorted(p.iterdir()) if f.name.startswith("sample") and f.suffix.lower() in AUDIO_EXTS), None)
        if sample is None or not sample.exists():
            sys.exit(f"[tts] no sample audio found in {p}")
        return sample, meta
    if not p.exists():
        sys.exit(f"[tts] voice file not found: {p}")
    meta_path = p.parent / "meta.yaml"
    return p, (yaml.safe_load(meta_path.read_text()) if meta_path.exists() else None)


def prepare_reference(src, dst, max_seconds):
    """Any audio format -> mono 24 kHz 16-bit WAV, leading silence removed, cut at the last pause before
    max_seconds (a word cut off mid-way at the end of the reference degrades Qwen3 ICL cloning)."""
    full = Path(dst).with_suffix(".full.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                    "-af", "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.2",
                    "-t", str(max_seconds + 1), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(full)], check=True)
    log = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", str(full), "-af",
                          "silencedetect=noise=-35dB:d=0.25", "-f", "null", "-"], capture_output=True, text=True).stderr
    pauses = [float(line.split("silence_start:")[1]) for line in log.splitlines() if "silence_start:" in line]
    pauses = [p for p in pauses if max_seconds / 2 <= p <= max_seconds]
    cut = pauses[-1] + 0.15 if pauses else max_seconds
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(full), "-t", f"{cut:.2f}",
                    "-c:a", "pcm_s16le", str(dst)], check=True)
    full.unlink()
    return cut


def auto_transcript(sample, ref_wav, max_seconds, language, models_dir, tts_cfg):
    """Transcribe the trimmed reference with faster-whisper, cached per (sample hash, max_ref_seconds).
    Returns (text, 'cached' | 'new')."""
    cache_path = sample.parent / "transcript_cache.txt"
    key = f"{hashlib.sha256(sample.read_bytes()).hexdigest()}:{max_seconds}:pause-cut"
    cache = (yaml.safe_load(cache_path.read_text()) if cache_path.exists() else None) or {}
    if cache.get(key):
        return cache[key], "cached"

    import numpy as np
    import torch
    from faster_whisper import WhisperModel

    # Decode with ffmpeg: faster-whisper's own PyAV decoder passes a metadata_errors kwarg that PyAV 19.x rejects.
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(ref_wav), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    audio = np.frombuffer(pcm, dtype=np.float32)

    free_before = torch.cuda.mem_get_info()[0]
    model = WhisperModel(tts_cfg.get("whisper_model", "large-v3-turbo"), device="cuda", compute_type="float16",
                         download_root=str(Path(models_dir) / "faster-whisper"),
                         revision=tts_cfg.get("whisper_revision"))
    used_gib = (free_before - torch.cuda.mem_get_info()[0]) / 2**30
    segments, _ = model.transcribe(audio, language=WHISPER_LANG.get(language), beam_size=5)
    text = " ".join(s.text.strip() for s in segments).strip()
    del model
    gc.collect()
    print(f"[tts] whisper transcript ({used_gib:.1f} GiB VRAM, freed): {text!r}")

    cache[key] = text
    cache_path.write_text(yaml.safe_dump(cache, allow_unicode=True, width=1000))
    return text, "new"


def run_qwen3(texts, outs, language, models_dir, ref_wav, ref_text, tts_cfg):
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    attn = tts_cfg.get("qwen3_attention", "sdpa")
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(
        str(Path(models_dir) / "qwen3-tts" / "Qwen3-TTS-12Hz-1.7B-Base"),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=attn,
    )
    load_s = time.time() - t0

    t0 = time.time()
    prompt = model.create_voice_clone_prompt(ref_audio=str(ref_wav), ref_text=ref_text or None,
                                             x_vector_only_mode=not ref_text)
    batch = tts_cfg.get("batch_size", 8)
    total_audio = 0.0
    for i in range(0, len(texts), batch):
        wavs, sr = model.generate_voice_clone(text=texts[i:i + batch], language=language, voice_clone_prompt=prompt)
        for wav, out in zip(wavs, outs[i:i + batch]):
            sf.write(out, wav, sr)
            total_audio += len(wav) / sr
    gen_s = time.time() - t0
    return load_s, gen_s, total_audio, f"attn={attn}, batch_size={batch}"


def run_indextts2(texts, outs, language, models_dir, ref_wav, ref_text, tts_cfg):
    import soundfile as sf

    repo = Path(models_dir) / "index-tts"
    sys.path.insert(0, str(repo))
    from indextts.infer_v2 import IndexTTS2

    ckpt = repo / "checkpoints_2"
    t0 = time.time()
    tts = IndexTTS2(cfg_path=str(ckpt / "config.yaml"), model_dir=str(ckpt),
                    use_fp16=True, use_cuda_kernel=False, use_deepspeed=False)
    load_s = time.time() - t0

    t0 = time.time()
    total_audio = 0.0
    for text, out in zip(texts, outs):
        tts.infer(spk_audio_prompt=str(ref_wav), text=text, output_path=out, verbose=False)
        total_audio += sf.info(out).duration
    gen_s = time.time() - t0
    return load_s, gen_s, total_audio, "fp16"


def main():
    ap = argparse.ArgumentParser(description="Text chunk(s) + voice sample -> WAV(s)")
    ap.add_argument("--text", help="text to speak (one chunk); use with --out")
    ap.add_argument("--text-file", help="read one chunk from this file; use with --out")
    ap.add_argument("--out", help="output .wav path (single-chunk mode)")
    ap.add_argument("--chunks-file", help="one chunk per line (batch mode); use with --out-dir")
    ap.add_argument("--out-dir", help="batch output folder: chunk_000.wav, chunk_001.wav, ...")
    ap.add_argument("--voice", required=True, help="voice folder (assets/voices/<name>) or audio file")
    ap.add_argument("--engine", choices=["qwen3", "indextts2"], help="default: tts.engine in config.yaml")
    ap.add_argument("--language", help="qwen3 only, e.g. English or Auto (default: tts.language in config.yaml)")
    ap.add_argument("--ref-text", help="transcript of the voice sample (default: meta.yaml 'transcript', else auto)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()

    if args.chunks_file:
        if not args.out_dir:
            sys.exit("[tts] --chunks-file needs --out-dir")
        texts = [line.strip() for line in Path(args.chunks_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        outs = [str(out_dir / f"chunk_{i:03d}.wav") for i in range(len(texts))]
    else:
        text = Path(args.text_file).read_text(encoding="utf-8").strip() if args.text_file else (args.text or "").strip()
        if not text or not args.out:
            sys.exit("[tts] give --text/--text-file with --out, or --chunks-file with --out-dir")
        texts, outs = [text], [args.out]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if not texts:
        sys.exit("[tts] no text to speak")

    paths, tts_cfg = load_config(args.config)
    engine_name = args.engine or tts_cfg.get("engine", "qwen3")
    language = args.language or tts_cfg.get("language", "English")
    models_dir = Path(paths.get("models", ROOT / "models")).expanduser()
    max_ref = tts_cfg.get("max_ref_seconds", 15)

    sample, meta = resolve_voice(args.voice)
    if meta is None or meta.get("consent") is not True:
        sys.exit(f"[tts] refusing: {sample.parent}/meta.yaml is missing or does not say 'consent: true'")

    with tempfile.TemporaryDirectory() as tmp:
        ref_wav = Path(tmp) / "ref.wav"
        ref_seconds = prepare_reference(sample, ref_wav, max_ref)
        print(f"[tts] reference: first {ref_seconds:.1f}s of {sample.name} (cut at a pause, max {max_ref}s)")

        ref_text = (args.ref_text if args.ref_text is not None else (meta.get("transcript") or "")).strip()
        whisper_s = 0.0
        if engine_name != "qwen3":
            mode = "speaker prompt (indextts2 needs no transcript)"
        elif ref_text:
            mode = "ICL (transcript from " + ("--ref-text" if args.ref_text is not None else "meta.yaml") + ")"
        else:
            t0 = time.time()
            ref_text, how = auto_transcript(sample, ref_wav, max_ref, language, models_dir, tts_cfg)
            whisper_s = time.time() - t0
            mode = f"ICL (auto transcript, {how})" if ref_text else "x-vector only (whisper heard no speech)"
        print(f"[tts] clone mode: {mode}")

        engine = run_qwen3 if engine_name == "qwen3" else run_indextts2
        load_s, gen_s, audio_s, note = engine(texts, outs, language, models_dir, ref_wav, ref_text, tts_cfg)

    import torch
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"[tts] engine={engine_name} ({note}) | chunks {len(texts)} | whisper {whisper_s:.1f}s | load {load_s:.1f}s | "
          f"generate {gen_s:.1f}s | audio {audio_s:.1f}s | RTF {gen_s / max(audio_s, 1e-6):.2f} | "
          f"peak VRAM (torch) {peak:.1f} GiB | clone mode: {mode}")


if __name__ == "__main__":
    main()
