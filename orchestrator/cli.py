"""Avatar Studio CLI: script + avatar + voice -> finished video.

  ~/miniforge3/envs/as-orch/bin/python -m orchestrator.cli run \
      --script script.txt --avatar ashir --voice ashir

Creates jobs/<job_id>/ (job_id defaults to a timestamp). Re-run with the same --job-id to resume:
finished steps are skipped, so a crashed LatentSync job continues from the next unfinished segment.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import yaml

from orchestrator.pipeline import run_job

ROOT = Path(__file__).resolve().parents[1]


def read_script(path):
    return sys.stdin.read() if path == "-" else Path(path).read_text()


def invalidate_after_script_change(job_dir):
    for name in ("chunks.txt", "speech.wav", "lipsync.mp4", "final.mp4"):
        (job_dir / name).unlink(missing_ok=True)
    shutil.rmtree(job_dir / "tts", ignore_errors=True)
    shutil.rmtree(job_dir / "lipsync_segments", ignore_errors=True)


def cmd_run(args):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    jobs = ROOT / cfg["paths"]["jobs"]
    jobs.mkdir(parents=True, exist_ok=True)
    job_id = args.job_id or time.strftime("%Y%m%d-%H%M%S")
    job_dir = jobs / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    text = read_script(args.script)
    script_dst = job_dir / "script.txt"
    if script_dst.exists() and script_dst.read_text() != text:
        print(f"[cli] script changed for job {job_id}; redoing TTS and everything after it")
        invalidate_after_script_change(job_dir)
    script_dst.write_text(text)

    params = {
        "avatar": args.avatar,
        "voice": args.voice,
        "tts_engine": args.tts_engine,
        "lipsync_engine": args.lipsync_engine,
    }
    (job_dir / "params.yaml").write_text(yaml.safe_dump({k: v for k, v in params.items() if v}, sort_keys=False))
    out = run_job(job_dir, params, cfg)
    print(out)


def main():
    ap = argparse.ArgumentParser(description="Avatar Studio orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="script + avatar + voice -> jobs/<id>/final.mp4")
    run.add_argument("--script", required=True, help="path to a text file, or - for stdin")
    run.add_argument("--avatar", required=True, help="name under assets/avatars/")
    run.add_argument("--voice", required=True, help="name under assets/voices/")
    run.add_argument("--job-id", help="job folder name; reuse to resume a previous run (default: timestamp)")
    run.add_argument("--tts-engine", choices=["qwen3", "indextts2"], help="default: tts.engine in config.yaml")
    run.add_argument("--lipsync-engine", choices=["latentsync", "musetalk"],
                     help="default: lipsync.engine (latentsync = quality, musetalk = fast draft)")
    run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
