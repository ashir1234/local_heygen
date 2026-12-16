"""Final encode: lip-synced video + speech -> deliverable MP4.

  python -m orchestrator.mux --video lipsync.mp4 [--audio speech.wav] --out final.mp4

Audio is normalized to mux.loudness_lufs with ffmpeg's two-pass loudnorm and encoded as AAC.
--audio defaults to the video's own audio track; pass the original speech WAV to avoid decoding AAC twice.
H.264 video is copied as-is (the lip-sync stage already encodes it); anything else is encoded with libx264.
The MP4 is written with +faststart so it starts playing before it has fully downloaded.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def probe_video_codec(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name,pix_fmt", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    streams = json.loads(out).get("streams", [])
    if not streams:
        sys.exit(f"[mux] no video stream in {path}")
    return streams[0]["codec_name"], streams[0].get("pix_fmt")


def measure_loudness(audio, target):
    """First loudnorm pass: returns the measured values ffmpeg prints as JSON at the end of stderr."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(audio), "-vn", "-af",
                          f"loudnorm=I={target['I']}:TP={target['TP']}:LRA={target['LRA']}:print_format=json",
                          "-f", "null", "-"], check=True, capture_output=True, text=True).stderr
    return json.loads(err[err.rindex("{"):err.rindex("}") + 1])


def mux(video, audio, out, cfg):
    target = {"I": cfg["loudness_lufs"], "TP": cfg["true_peak_db"], "LRA": cfg["loudness_range"]}
    m = measure_loudness(audio, target)
    loudnorm = (f"loudnorm=I={target['I']}:TP={target['TP']}:LRA={target['LRA']}"
                f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
                f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")

    codec, pix_fmt = probe_video_codec(video)
    if codec == "h264" and pix_fmt == "yuv420p":
        vargs = ["-vcodec", "copy"]
    else:
        vargs = ["-vcodec", "libx264", "-preset", cfg["preset"], "-crf", str(cfg["crf"]), "-pix_fmt", "yuv420p"]

    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(audio),
                    "-map", "0:v:0", "-map", "1:a:0", *vargs,
                    "-af", loudnorm, "-ar", str(cfg["audio_rate"]), "-acodec", "aac", "-b:a", cfg["audio_bitrate"],
                    "-shortest", "-movflags", "+faststart", str(out)], check=True)
    return m, vargs[1]


def main():
    ap = argparse.ArgumentParser(description="Lip-synced video + speech -> final MP4 (loudness, AAC, faststart)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", help="speech audio (default: the video's audio track)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())["mux"]
    Path(args.out).resolve().parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, vcodec = mux(args.video, args.audio or args.video, args.out, cfg)
    print(f"[mux] loudness {float(m['input_i']):.1f} -> {cfg['loudness_lufs']} LUFS | video {vcodec} | "
          f"{time.time() - t0:.1f}s | -> {args.out}")


if __name__ == "__main__":
    main()
