"""Avatar preparation: normalize the source video and verify one clear face.

  python -m orchestrator.avatar prepare <name> [--force]

Reads  assets/avatars/<name>/source.* + meta.yaml (consent must be true)
Writes assets/avatars/<name>/cache/video.mp4   25 fps, shorter side <= 1080, no audio
       assets/avatars/<name>/cache/prep.yaml   source hash, settings, face-detection stats
Re-running is instant unless the source file or the settings changed.
"""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def avatar_dir(cfg, name):
    return ROOT / cfg["paths"]["assets"] / "avatars" / name


def check_consent(folder):
    meta_path = folder / "meta.yaml"
    meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else None
    if not meta or meta.get("consent") is not True:
        sys.exit(f"[avatar] refusing: {meta_path} is missing or does not say 'consent: true'")
    return meta


def find_source(folder, meta):
    if meta.get("source"):
        src = folder / meta["source"]
    else:
        src = next((f for f in sorted(folder.iterdir()) if f.stem == "source" and f.suffix.lower() in VIDEO_EXTS), None)
    if src is None or not src.exists():
        sys.exit(f"[avatar] no source video found in {folder} (expected source.mp4)")
    return src


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(src, dst, a):
    short = a["max_short_side"]
    # Cap the shorter side at `short` (never upscale); -2 keeps the aspect ratio with an even size.
    scale = (f"scale=w='if(lte(iw,ih),min(iw,{short}),-2)':h='if(lte(iw,ih),-2,min(ih,{short}))'")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an",
           "-vf", f"{scale},fps={a['fps']},format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(a["crf"]), str(dst)]
    subprocess.run(cmd, check=True)


def face_stats(video, model_path, every, min_score):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # YuNet is trained on faces up to ~300 px, so detect on a downscaled frame.
    s = 640 / max(w, h)
    dw, dh = round(w * s), round(h * s)
    det = cv2.FaceDetectorYN.create(str(model_path), "", (dw, dh), score_threshold=min_score)

    counts = {"one": 0, "none": 0, "multiple": 0}
    bad_times, face_heights, centers = [], [], []
    idx = total = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every == 0:
            _, faces = det.detect(cv2.resize(frame, (dw, dh)))
            n = 0 if faces is None else len(faces)
            if n == 1:
                counts["one"] += 1
                x, y, fw, fh = faces[0][:4] / s
                face_heights.append(fh / h)
                centers.append(((x + fw / 2) / w, (y + fh / 2) / h))
            else:
                counts["none" if n == 0 else "multiple"] += 1
                bad_times.append(round(idx / fps, 1))
            total += 1
        idx += 1
    cap.release()

    return {
        "width": w, "height": h, "fps": round(fps, 3), "frames": idx, "duration_s": round(idx / fps, 2),
        "frames_checked": total,
        "frames_one_face": counts["one"], "frames_no_face": counts["none"], "frames_multiple_faces": counts["multiple"],
        "coverage": round(counts["one"] / max(total, 1), 4),
        "face_height_median": round(float(np.median(face_heights)), 3) if face_heights else None,
        "face_center_spread": round(float(np.std(np.array(centers), axis=0).max()), 3) if centers else None,
        "bad_times_s": bad_times[:20],
    }


def prepare(name, force=False):
    cfg = load_config()
    a = cfg["avatar"]
    folder = avatar_dir(cfg, name)
    if not folder.is_dir():
        sys.exit(f"[avatar] no such avatar folder: {folder}")
    meta = check_consent(folder)
    src = find_source(folder, meta)

    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    out, info_path = cache / "video.mp4", cache / "prep.yaml"
    settings = {k: a[k] for k in ("fps", "max_short_side", "crf", "face_model", "face_check_every", "face_min_score")}
    src_hash = file_sha256(src)

    if not force and out.exists() and info_path.exists():
        info = yaml.safe_load(info_path.read_text())
        if info.get("source_sha256") == src_hash and info.get("settings") == settings:
            print(f"[avatar] {name}: cache is up to date ({out})")
            return check_passed(name, info, a)

    t0 = time.time()
    normalize(src, out, a)
    t_norm = time.time() - t0
    t0 = time.time()
    stats = face_stats(out, Path(cfg["paths"]["models"]) / a["face_model"], a["face_check_every"], a["face_min_score"])
    t_face = time.time() - t0

    info = {"source": src.name, "source_sha256": src_hash, "settings": settings,
            "prepared": time.strftime("%Y-%m-%d %H:%M:%S"),
            "timing_s": {"normalize": round(t_norm, 1), "face_check": round(t_face, 1)}, **stats}
    info["face_check_passed"] = stats["coverage"] >= a["min_coverage"]
    info_path.write_text(yaml.safe_dump(info, sort_keys=False))
    print(yaml.safe_dump(info, sort_keys=False))
    return check_passed(name, info, a)


def check_passed(name, info, a):
    if not info["face_check_passed"]:
        sys.exit(f"[avatar] {name}: only {info['coverage']:.0%} of checked frames have exactly one face "
                 f"(need {a['min_coverage']:.0%}). Problem timestamps (s): {info['bad_times_s']}")
    print(f"[avatar] {name}: ready ({info['coverage']:.1%} face coverage)")
    return info


def main():
    ap = argparse.ArgumentParser(description="Prepare an avatar source video")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="normalize video + face check (cached)")
    p.add_argument("name", help="folder name under assets/avatars/")
    p.add_argument("--force", action="store_true", help="ignore the cache and redo")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.name, args.force)


if __name__ == "__main__":
    main()
