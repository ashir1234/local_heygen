"""Script -> finished video, as a job in jobs/<job_id>/.

Steps (each runs its stage as a subprocess in that stage's own env, files in between):
  1. avatar   orchestrator.avatar prepare (cached per avatar)
  2. chunks   chunking.split_script -> chunks.txt
  3. tts      stages/tts/run.py batch mode -> tts/chunk_000.wav, ...
  4. speech   chunks joined with pauses -> speech.wav
  5. lipsync  stages/lipsync/run.py -> lipsync.mp4
  6. final    orchestrator.mux (loudness, AAC, faststart) -> final.mp4

A step is skipped when its output already exists, so re-running a job (--resume) continues where it stopped.
Everything is logged to jobs/<job_id>/log.txt with timings.
"""
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import yaml

from orchestrator.avatar import check_consent
from orchestrator.chunking import split_script
from orchestrator.mux import mux

ROOT = Path(__file__).resolve().parents[1]


class Job:
    def __init__(self, job_dir):
        self.dir = Path(job_dir)
        self.log_path = self.dir / "log.txt"
        self.timings = {}

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def run(self, cmd):
        """Run a stage; its full output goes to log.txt, its [tagged] summary lines also to the console."""
        with open(self.log_path, "a") as f:
            f.write(f"$ {' '.join(map(str, cmd))}\n")
            f.flush()
            proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if line.startswith("["):
                    print("    " + line.rstrip(), flush=True)
        if proc.wait() != 0:
            self.log(f"FAILED (exit {proc.returncode}); see {self.log_path}")
            sys.exit(1)

    def step(self, name, output, fn):
        if Path(output).exists():
            self.log(f"[{name}] done already, skipping ({Path(output).name})")
            return
        self.log(f"[{name}] start")
        t0 = time.time()
        fn()
        self.timings[name] = time.time() - t0
        self.log(f"[{name}] done in {self.timings[name]:.1f}s")


def _wav_mono_s16(path, rate):
    """Load any ffmpeg-readable audio as mono int16 at `rate`."""
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate),
                          "-f", "s16le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(pcm, np.int16)


def join_chunks(wavs, ends_paragraph, pause_ms, paragraph_pause_ms, out, rate=24000):
    """Concatenate TTS chunks as mono 24 kHz WAV, with silence between them (longer between paragraphs)."""
    parts = []
    for i, (path, para_end) in enumerate(zip(wavs, ends_paragraph)):
        parts.append(_wav_mono_s16(path, rate))
        if i < len(wavs) - 1:
            parts.append(np.zeros(int(rate * (paragraph_pause_ms if para_end else pause_ms) / 1000), np.int16))
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.concatenate(parts).tobytes())
    return sum(len(p) for p in parts) / rate


def run_job(job_dir, params, cfg):
    job = Job(job_dir)
    d = job.dir
    assets = ROOT / cfg["paths"]["assets"]
    avatar_dir = assets / "avatars" / params["avatar"]
    voice_dir = assets / "voices" / params["voice"]
    ocfg = cfg["orchestrator"]
    tts_engine = params.get("tts_engine") or cfg["tts"]["engine"]
    lip_engine = params.get("lipsync_engine") or cfg["lipsync"]["engine"]

    job.log(f"job {d.name}: avatar={params['avatar']} voice={params['voice']} tts={tts_engine} lipsync={lip_engine}")
    check_consent(avatar_dir)
    check_consent(voice_dir)
    t_start = time.time()

    job.run([sys.executable, "-m", "orchestrator.avatar", "prepare", params["avatar"]])

    chunks = split_script((d / "script.txt").read_text(), ocfg["max_chunk_chars"])
    if not chunks:
        sys.exit("[chunks] script is empty")

    def write_chunks():
        (d / "chunks.txt").write_text("".join(text + "\n" for text, _ in chunks))
    job.step("chunks", d / "chunks.txt", write_chunks)
    job.log(f"[chunks] {len(chunks)} chunks from {len((d / 'script.txt').read_text().split())} words")

    wavs = [d / "tts" / f"chunk_{i:03d}.wav" for i in range(len(chunks))]
    job.step("tts", wavs[-1], lambda: job.run(
        [cfg["tts"]["python"][tts_engine], "stages/tts/run.py", "--engine", tts_engine, "--voice", voice_dir,
         "--chunks-file", d / "chunks.txt", "--out-dir", d / "tts"]))

    job.step("speech", d / "speech.wav", lambda: job.log("[speech] {:.1f}s of speech".format(join_chunks(
        wavs, [end for _, end in chunks], ocfg["pause_ms"], ocfg["paragraph_pause_ms"], d / "speech.wav"))))

    job.step("lipsync", d / "lipsync.mp4", lambda: job.run(
        [cfg["lipsync"]["python"][lip_engine], "stages/lipsync/run.py", "--engine", lip_engine,
         "--video", avatar_dir, "--audio", d / "speech.wav", "--out", d / "lipsync.mp4"]))

    def do_mux():
        m, vcodec = mux(d / "lipsync.mp4", d / "speech.wav", d / "final.mp4", cfg["mux"])
        job.log(f"[mux] loudness {float(m['input_i']):.1f} -> {cfg['mux']['loudness_lufs']} LUFS | video {vcodec}")
    job.step("final", d / "final.mp4", do_mux)

    with wave.open(str(d / "speech.wav")) as w:
        speech_s = w.getnframes() / w.getframerate()
    total = time.time() - t_start
    # Count skipped steps so a resumed job still reports overall wall time honestly.
    steps = " | ".join(f"{k} {v:.0f}s" for k, v in job.timings.items()) or "all steps cached"
    job.log(f"[done] {speech_s:.1f}s video in {total:.0f}s ({total / max(speech_s, 1e-6):.1f}x real time) | {steps}")
    job.log(f"[done] -> {d / 'final.mp4'}")
    return d / "final.mp4"
