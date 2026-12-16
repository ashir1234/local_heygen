"""TTS stage: one chunk of text + a voice sample -> WAV in that voice.

Run with the python of the engine's env:
  qwen3:     ~/miniforge3/envs/as-tts/bin/python stages/tts/run.py --engine qwen3 ...
  indextts2: ~/avatar-studio-models/index-tts/.venv/bin/python stages/tts/run.py --engine indextts2 ...

Example:
  python stages/tts/run.py --text "Hello there." --voice assets/voices/ashir --out out.wav
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
AUDIO_EXTS = (".wav", ".ogg", ".mp3", ".m4a", ".flac", ".opus", ".webm")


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
    """Any audio format -> mono 24 kHz 16-bit WAV, trimmed to max_seconds."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", str(max_seconds),
           "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True)


def run_qwen3(args, models_dir, ref_wav, ref_text, attn):
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(
        str(Path(models_dir) / "qwen3-tts" / "Qwen3-TTS-12Hz-1.7B-Base"),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=attn,
    )
    load_s = time.time() - t0

    t0 = time.time()
    kwargs = dict(text=args.text, language=args.language, ref_audio=str(ref_wav))
    if ref_text:
        kwargs["ref_text"] = ref_text
    else:
        kwargs["x_vector_only_mode"] = True
    wavs, sr = model.generate_voice_clone(**kwargs)
    gen_s = time.time() - t0

    sf.write(args.out, wavs[0], sr)
    return load_s, gen_s, len(wavs[0]) / sr, f"attn={attn}, ref_text={'yes' if ref_text else 'no (x-vector only)'}"


def run_indextts2(args, models_dir, ref_wav, ref_text, attn):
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
    tts.infer(spk_audio_prompt=str(ref_wav), text=args.text, output_path=args.out, verbose=False)
    gen_s = time.time() - t0

    info = sf.info(args.out)
    return load_s, gen_s, info.duration, "fp16"


def main():
    ap = argparse.ArgumentParser(description="Text chunk + voice sample -> WAV")
    ap.add_argument("--text", help="text to speak (one chunk)")
    ap.add_argument("--text-file", help="read the text from this file instead")
    ap.add_argument("--voice", required=True, help="voice folder (assets/voices/<name>) or audio file")
    ap.add_argument("--out", required=True, help="output .wav path")
    ap.add_argument("--engine", choices=["qwen3", "indextts2"], help="default: tts.engine in config.yaml")
    ap.add_argument("--language", help="qwen3 only, e.g. English or Auto (default: tts.language in config.yaml)")
    ap.add_argument("--ref-text", help="transcript of the voice sample (default: meta.yaml 'transcript')")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()

    if args.text_file:
        args.text = Path(args.text_file).read_text(encoding="utf-8").strip()
    if not args.text:
        sys.exit("[tts] give --text or --text-file")

    paths, tts_cfg = load_config(args.config)
    args.engine = args.engine or tts_cfg.get("engine", "qwen3")
    args.language = args.language or tts_cfg.get("language", "Auto")
    models_dir = Path(paths.get("models", ROOT / "models")).expanduser()

    sample, meta = resolve_voice(args.voice)
    if meta is None or meta.get("consent") is not True:
        sys.exit(f"[tts] refusing: {sample.parent}/meta.yaml is missing or does not say 'consent: true'")
    ref_text = args.ref_text if args.ref_text is not None else ((meta or {}).get("transcript") or "")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ref_wav = Path(tmp) / "ref.wav"
        prepare_reference(sample, ref_wav, tts_cfg.get("max_ref_seconds", 15))
        engine = run_qwen3 if args.engine == "qwen3" else run_indextts2
        load_s, gen_s, dur_s, note = engine(args, models_dir, ref_wav, ref_text.strip(),
                                            tts_cfg.get("qwen3_attention", "sdpa"))

    peak = ""
    try:
        import torch
        peak = f" | peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    except Exception:
        pass
    print(f"[tts] engine={args.engine} ({note}) | load {load_s:.1f}s | generate {gen_s:.1f}s | "
          f"audio {dur_s:.1f}s | RTF {gen_s / max(dur_s, 1e-6):.2f}{peak} | -> {args.out}")


if __name__ == "__main__":
    main()
