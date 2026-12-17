"""Gradio UI for Avatar Studio.

  ~/miniforge3/envs/as-orch/bin/python -m orchestrator.app            # 127.0.0.1 only
  ~/miniforge3/envs/as-orch/bin/python -m orchestrator.app --lan      # LAN + basic auth

Generate runs the same pipeline as the CLI (subprocess per stage). Progress is the job log, streamed live.
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
import yaml

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".opus", ".m4a", ".flac", ".aac", ".webm"}


def load_cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def orch_python(cfg):
    return cfg["orchestrator"]["python"]


def list_assets(kind):
    """Names under assets/<kind>/ whose meta.yaml says consent: true."""
    root = ROOT / load_cfg()["paths"]["assets"] / kind
    if not root.exists():
        return []
    out = []
    for folder in sorted(root.iterdir()):
        meta_path = folder / "meta.yaml"
        if not meta_path.exists():
            continue
        meta = yaml.safe_load(meta_path.read_text()) or {}
        if meta.get("consent") is True:
            label = meta.get("display_name") or folder.name
            out.append((f"{label} ({folder.name})", folder.name))
    return out


def choices(kind):
    items = list_assets(kind)
    return [label for label, _ in items], {label: name for label, name in items}


def estimate(script):
    words = len(re.findall(r"\S+", script or ""))
    # ~2.7 words/s from our Qwen3 paragraph runs; lip-sync is ~10x real time with LatentSync.
    speech_s = words / 2.7 if words else 0
    return f"{words} words · ~{speech_s:.0f}s speech · LatentSync ~{speech_s * 10 / 60:.0f}–{speech_s * 12 / 60:.0f} min"


def job_history():
    jobs = ROOT / load_cfg()["paths"]["jobs"]
    rows = []
    if jobs.exists():
        for d in sorted(jobs.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            final = d / "final.mp4"
            if final.exists():
                rows.append([d.name, time.strftime("%Y-%m-%d %H:%M", time.localtime(final.stat().st_mtime)),
                             f"{final.stat().st_size / 1e6:.1f} MB"])
    return rows[:30]


def refresh_dropdowns():
    a_labels, _ = choices("avatars")
    v_labels, _ = choices("voices")
    hist = job_history()
    a_val = a_labels[0] if a_labels else None
    v_val = v_labels[0] if v_labels else None
    return (gr.update(choices=a_labels, value=a_val), gr.update(choices=v_labels, value=v_val), hist)


def generate(script, avatar_label, voice_label, engine, progress=gr.Progress(track_tqdm=False)):
    cfg = load_cfg()
    _, a_map = choices("avatars")
    _, v_map = choices("voices")
    if not (script or "").strip():
        raise gr.Error("Enter a script")
    if not avatar_label or avatar_label not in a_map:
        raise gr.Error("Pick a consented avatar")
    if not voice_label or voice_label not in v_map:
        raise gr.Error("Pick a consented voice")

    job_id = time.strftime("%Y%m%d-%H%M%S")
    job_dir = ROOT / cfg["paths"]["jobs"] / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "script.txt").write_text(script.strip() + "\n")
    log_path = job_dir / "log.txt"

    cmd = [orch_python(cfg), "-m", "orchestrator.cli", "run",
           "--script", str(job_dir / "script.txt"),
           "--avatar", a_map[avatar_label], "--voice", v_map[voice_label],
           "--job-id", job_id, "--lipsync-engine", engine]
    try:
        progress(0, desc="starting")
    except Exception:
        pass
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip())
        if line.startswith("[") or " start" in line or " done" in line:
            try:
                progress(min(0.95, 0.05 + 0.15 * sum(1 for l in lines if "] done" in l or "] start" in l)),
                         desc=line.strip()[:80])
            except Exception:
                pass
        yield "\n".join(lines[-40:]), None, job_history()
    if proc.wait() != 0:
        raise gr.Error(f"Job failed; see {log_path}")
    final = job_dir / "final.mp4"
    try:
        progress(1, desc="done")
    except Exception:
        pass
    yield "\n".join(lines[-40:]), str(final), job_history()


def _safe_name(name):
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_").lower()
    if not name:
        raise gr.Error("Name is required (letters, numbers, _ -)")
    return name


def add_avatar(upload, name, display_name, owner, consent):
    if not consent:
        raise gr.Error("Consent must be checked — only use faces of people who agreed")
    if upload is None:
        raise gr.Error("Upload a source video")
    cfg = load_cfg()
    folder = ROOT / cfg["paths"]["assets"] / "avatars" / _safe_name(name)
    if folder.exists():
        raise gr.Error(f"Avatar '{folder.name}' already exists")
    folder.mkdir(parents=True)
    src = Path(getattr(upload, "name", upload))
    dest = folder / f"source{src.suffix.lower()}"
    if dest.suffix not in VIDEO_EXTS:
        raise gr.Error(f"Unsupported video type {dest.suffix}")
    shutil.copy2(src, dest)
    (folder / "meta.yaml").write_text(yaml.safe_dump({
        "display_name": (display_name or folder.name).strip(),
        "owner": (owner or "").strip() or folder.name,
        "consent": True,
        "created": time.strftime("%Y-%m-%d"),
        "source": dest.name,
    }, sort_keys=False))
    proc = subprocess.run([orch_python(cfg), "-m", "orchestrator.avatar", "prepare", folder.name],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        shutil.rmtree(folder, ignore_errors=True)
        raise gr.Error(proc.stdout + proc.stderr or "avatar prepare failed")
    a_labels, _ = choices("avatars")
    return f"Added avatar '{folder.name}'", gr.update(choices=a_labels, value=next(
        l for l, n in list_assets("avatars") if n == folder.name))


def add_voice(upload, name, display_name, owner, consent, transcript):
    if not consent:
        raise gr.Error("Consent must be checked — only use voices of people who agreed")
    if upload is None:
        raise gr.Error("Upload a voice sample")
    cfg = load_cfg()
    folder = ROOT / cfg["paths"]["assets"] / "voices" / _safe_name(name)
    if folder.exists():
        raise gr.Error(f"Voice '{folder.name}' already exists")
    folder.mkdir(parents=True)
    src = Path(getattr(upload, "name", upload))
    dest = folder / f"sample{src.suffix.lower()}"
    if dest.suffix not in AUDIO_EXTS:
        raise gr.Error(f"Unsupported audio type {dest.suffix}")
    shutil.copy2(src, dest)
    (folder / "meta.yaml").write_text(yaml.safe_dump({
        "display_name": (display_name or folder.name).strip(),
        "owner": (owner or "").strip() or folder.name,
        "consent": True,
        "created": time.strftime("%Y-%m-%d"),
        "sample": dest.name,
        "transcript": (transcript or "").strip(),
    }, sort_keys=False))
    v_labels, _ = choices("voices")
    return f"Added voice '{folder.name}'", gr.update(choices=v_labels, value=next(
        l for l, n in list_assets("voices") if n == folder.name))


def build_ui():
    a_labels, _ = choices("avatars")
    v_labels, _ = choices("voices")
    with gr.Blocks(title="Avatar Studio") as demo:
        gr.Markdown("# Avatar Studio\nLocal lip-synced avatar videos. Consent is required for every face and voice.")
        with gr.Tab("Generate"):
            script = gr.Textbox(label="Script", lines=10, placeholder="One paragraph per blank line…")
            est = gr.Markdown(estimate(""))
            script.change(lambda s: estimate(s), script, est)
            with gr.Row():
                avatar = gr.Dropdown(choices=a_labels, value=a_labels[0] if a_labels else None, label="Avatar")
                voice = gr.Dropdown(choices=v_labels, value=v_labels[0] if v_labels else None, label="Voice")
                engine = gr.Dropdown(choices=["latentsync", "musetalk"], value=load_cfg()["lipsync"]["engine"],
                                     label="Lip-sync engine",
                                     info="latentsync = sharper (~10× real time); musetalk = fast draft")
            gr.Markdown("*Face restore is not available (CodeFormer/GFPGAN licensing).*")
            go = gr.Button("Generate", variant="primary")
            log = gr.Textbox(label="Progress", lines=12, interactive=False)
            video = gr.Video(label="Result", interactive=False)
            hist = gr.Dataframe(headers=["job", "finished", "size"], value=job_history(),
                                label="Job history", interactive=False)
            go.click(generate, [script, avatar, voice, engine], [log, video, hist])

        with gr.Tab("Add avatar"):
            gr.Markdown("Upload a source clip of someone who consented. Hands away from the face; look at the camera.")
            av_file = gr.File(label="Source video", file_types=list(VIDEO_EXTS))
            with gr.Row():
                av_name = gr.Textbox(label="Folder name", placeholder="ashir")
                av_display = gr.Textbox(label="Display name")
                av_owner = gr.Textbox(label="Owner")
            av_consent = gr.Checkbox(label="I confirm this person consented to being used as an avatar", value=False)
            av_btn = gr.Button("Add avatar")
            av_msg = gr.Markdown()
            av_btn.click(add_avatar, [av_file, av_name, av_display, av_owner, av_consent], [av_msg, avatar])

        with gr.Tab("Add voice"):
            gr.Markdown("Upload a clean voice sample (WAV preferred). Speak the way you want the videos to sound.")
            vo_file = gr.File(label="Voice sample", file_types=list(AUDIO_EXTS))
            with gr.Row():
                vo_name = gr.Textbox(label="Folder name", placeholder="ashir")
                vo_display = gr.Textbox(label="Display name")
                vo_owner = gr.Textbox(label="Owner")
            vo_transcript = gr.Textbox(label="Transcript of the sample (optional)", lines=3)
            vo_consent = gr.Checkbox(label="I confirm this person consented to voice cloning", value=False)
            vo_btn = gr.Button("Add voice")
            vo_msg = gr.Markdown()
            vo_btn.click(add_voice, [vo_file, vo_name, vo_display, vo_owner, vo_consent, vo_transcript],
                         [vo_msg, voice])

        refresh = gr.Button("Refresh lists")
        refresh.click(refresh_dropdowns, outputs=[avatar, voice, hist])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", action="store_true",
                    help="bind to 0.0.0.0 and require HTTP basic auth (AVATAR_STUDIO_USER / AVATAR_STUDIO_PASSWORD)")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    ui = cfg.get("ui", {})
    port = args.port or ui.get("port", 7860)

    if args.lan:
        import os
        user = os.environ.get("AVATAR_STUDIO_USER") or ui.get("lan_user")
        password = os.environ.get("AVATAR_STUDIO_PASSWORD") or ui.get("lan_password")
        if not user or not password:
            sys.exit("[ui] --lan needs AVATAR_STUDIO_USER and AVATAR_STUDIO_PASSWORD (or ui.lan_user / ui.lan_password)")
        host, auth = "0.0.0.0", (user, password)
        print(f"[ui] LAN mode on http://0.0.0.0:{port} (basic auth)")
    else:
        host, auth = "127.0.0.1", None
        print(f"[ui] local only on http://127.0.0.1:{port}")

    build_ui().queue().launch(server_name=host, server_port=port, auth=auth, show_error=True)


if __name__ == "__main__":
    main()
