"""Lip-sync stage: avatar video + speech WAV -> video with re-synced mouth (audio muxed in).

  ~/miniforge3/envs/as-musetalk/bin/python stages/lipsync/run.py \
      --video assets/avatars/ashir --audio speech.wav --out lipsync.mp4 --engine musetalk
  ~/miniforge3/envs/as-latentsync/bin/python stages/lipsync/run.py ... --engine latentsync

Each engine runs in its own env (lipsync.python in config.yaml), so call run.py with the matching python.

--video takes a prepared avatar folder (uses cache/video.mp4 from `orchestrator.avatar prepare`).
If the audio is longer than the video, frames are ping-pong looped (forward, then reversed) so there are no jump cuts.

MuseTalk per-avatar cache (built on first use, reused while the video and settings are unchanged):
  <avatar>/cache/musetalk/info.yaml, frames/*.jpg, masks/*.png, data.pt (face boxes, mask boxes, VAE latents)
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    return cfg.get("paths", {}), cfg.get("lipsync", {})


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_avatar(path):
    folder = Path(path).resolve()
    if folder.is_file():
        folder = folder.parent.parent if folder.parent.name == "cache" else folder.parent
    meta_path = folder / "meta.yaml"
    meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else None
    if not meta or meta.get("consent") is not True:
        sys.exit(f"[lipsync] refusing: {meta_path} is missing or does not say 'consent: true'")
    video = folder / "cache" / "video.mp4"
    if not video.exists():
        sys.exit(f"[lipsync] {video} not found; run: python -m orchestrator.avatar prepare {folder.name}")
    return folder, video


def pingpong(i, n):
    """Frame index for output frame i: 0,1,..,n-1,n-2,..,1,0,1,.. (no repeated end frames)."""
    if n == 1:
        return 0
    k = i % (2 * n - 2)
    return k if k < n else 2 * n - 2 - k


def audio_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(out.strip())


# ----------------------------------------------------------------------------- MuseTalk

class MuseTalk:
    def __init__(self, repo, mcfg):
        import torch
        os.chdir(repo)  # MuseTalk loads configs/weights from paths relative to its repo root
        sys.path.insert(0, str(repo))
        from transformers import WhisperModel
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.utils import load_all_model

        self.torch = torch
        self.cfg = mcfg
        self.device = torch.device("cuda:0")
        self.vae, self.unet, self.pe = load_all_model(
            unet_model_path="models/musetalkV15/unet.pth", vae_type="sd-vae",
            unet_config="models/musetalkV15/musetalk.json", device=self.device)
        self.pe = self.pe.half().to(self.device)
        self.vae.vae = self.vae.vae.half().to(self.device)
        self.unet.model = self.unet.model.half().to(self.device)
        self.audio_processor = AudioProcessor(feature_extractor_path="models/whisper")
        self.whisper = WhisperModel.from_pretrained("models/whisper").to(self.device, dtype=self.unet.model.dtype).eval()
        self.whisper.requires_grad_(False)

    def settings(self):
        keys = ("extra_margin", "parsing_mode", "left_cheek_width", "right_cheek_width", "frame_jpeg_quality")
        return {"version": "v15", **{k: self.cfg[k] for k in keys}}

    def prepare(self, video, cache):
        """Face boxes, blend masks and VAE latents for every frame of the avatar video (one-time per avatar)."""
        import cv2
        import numpy as np
        from mmpose.apis import inference_topdown
        from mmpose.structures import merge_data_samples
        from musetalk.utils.preprocessing import model as dwpose, fa
        from musetalk.utils.face_parsing import FaceParsing
        from musetalk.utils.blending import get_image_prepare_material

        frames_dir, masks_dir = cache / "frames", cache / "masks"
        frames_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        q = 2 if self.cfg["frame_jpeg_quality"] >= 95 else 4
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-q:v", str(q),
                        str(frames_dir / "%06d.jpg")], check=True)
        frame_files = sorted(frames_dir.glob("*.jpg"))

        # Same box logic as MuseTalk's get_landmark_and_bbox (bbox_shift=0 for v1.5), one frame at a time.
        boxes = []
        for f in frame_files:
            frame = cv2.imread(str(f))
            kp = merge_data_samples(inference_topdown(dwpose, frame)).pred_instances.keypoints
            lm = kp[0][23:91].astype(np.int32)
            det = fa.get_detections_for_batch(np.asarray([frame]))[0]
            if det is None:
                boxes.append(None)
                continue
            half_face_y = lm[29][1]
            upper = max(0, half_face_y - (np.max(lm[:, 1]) - half_face_y))
            x1, y1, x2, y2 = int(np.min(lm[:, 0])), int(upper), int(np.max(lm[:, 0])), int(np.max(lm[:, 1]))
            if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
                x1, y1, x2, y2 = [int(v) for v in det]
            y2 = min(y2 + self.cfg["extra_margin"], frame.shape[0])
            boxes.append([x1, y1, x2, y2])

        missing = [i for i, b in enumerate(boxes) if b is None]
        valid = [i for i, b in enumerate(boxes) if b is not None]
        if not valid:
            sys.exit("[lipsync] MuseTalk found no face in any frame")
        for i in missing:  # reuse the nearest frame that has a face
            boxes[i] = boxes[min(valid, key=lambda j: abs(j - i))]

        fp = FaceParsing(left_cheek_width=self.cfg["left_cheek_width"], right_cheek_width=self.cfg["right_cheek_width"])
        latents, mask_boxes = [], []
        with self.torch.inference_mode():
            for i, f in enumerate(frame_files):
                frame = cv2.imread(str(f))
                x1, y1, x2, y2 = boxes[i]
                crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                latents.append(self.vae.get_latents_for_unet(crop).cpu())
                mask, crop_box = get_image_prepare_material(frame, boxes[i], fp=fp, mode=self.cfg["parsing_mode"])
                cv2.imwrite(str(masks_dir / f"{i + 1:06d}.png"), mask)
                mask_boxes.append(crop_box)
        self.torch.save({"boxes": boxes, "mask_boxes": mask_boxes, "latents": self.torch.cat(latents)}, cache / "data.pt")
        return len(frame_files), len(missing)

    def generate(self, cache, audio, out, fps):
        import cv2
        import numpy as np
        from musetalk.utils.blending import get_image_blending

        torch = self.torch
        data = torch.load(cache / "data.pt")
        boxes, mask_boxes, latents = data["boxes"], data["mask_boxes"], data["latents"]
        n = len(boxes)
        frame_files = sorted((cache / "frames").glob("*.jpg"))
        h, w = cv2.imread(str(frame_files[0])).shape[:2]

        t0 = time.time()
        dtype = self.unet.model.dtype
        feats, length = self.audio_processor.get_audio_feature(str(audio), weight_dtype=dtype)
        chunks = self.audio_processor.get_whisper_chunk(
            feats, self.device, dtype, self.whisper, length, fps=fps,
            audio_padding_length_left=self.cfg["audio_padding_left"],
            audio_padding_length_right=self.cfg["audio_padding_right"])
        t_audio = time.time() - t0
        total = len(chunks)

        enc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
             "-i", "-", "-i", str(audio), "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)],
            stdin=subprocess.PIPE)

        t0 = time.time()
        timesteps = torch.tensor([0], device=self.device)
        bs = self.cfg["batch_size"]
        with torch.inference_mode():
            for start in range(0, total, bs):
                idx = [pingpong(i, n) for i in range(start, min(start + bs, total))]
                audio_batch = self.pe(chunks[start:start + len(idx)].to(self.device))
                latent_batch = latents[idx].to(self.device, dtype=dtype)
                pred = self.unet.model(latent_batch, timesteps, encoder_hidden_states=audio_batch).sample
                recon = self.vae.decode_latents(pred.to(dtype=self.vae.vae.dtype))
                for k, face in zip(idx, recon):
                    frame = cv2.imread(str(frame_files[k]))
                    mask = cv2.imread(str(cache / "masks" / f"{k + 1:06d}.png"), cv2.IMREAD_GRAYSCALE)
                    x1, y1, x2, y2 = boxes[k]
                    face = cv2.resize(face.astype(np.uint8), (x2 - x1, y2 - y1))
                    enc.stdin.write(np.ascontiguousarray(get_image_blending(frame, face, boxes[k], mask, mask_boxes[k])).tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            sys.exit("[lipsync] ffmpeg encoding failed")
        return total, t_audio, time.time() - t0


def run_musetalk(args, models_dir, lcfg, avatar, video, fps):
    mcfg = lcfg["musetalk"]
    audio, out = Path(args.audio).resolve(), Path(args.out).resolve()
    cache = avatar / "cache" / "musetalk"

    t0 = time.time()
    mt = MuseTalk(Path(models_dir) / "MuseTalk", mcfg)
    t_load = time.time() - t0

    info_path = cache / "info.yaml"
    wanted = {"video_sha256": file_sha256(video), **mt.settings()}
    info = yaml.safe_load(info_path.read_text()) if info_path.exists() else None
    t_prep = 0.0
    if info and {k: info.get(k) for k in wanted} == wanted and (cache / "data.pt").exists():
        print(f"[lipsync] using cached MuseTalk avatar data ({cache})")
    else:
        print("[lipsync] preparing MuseTalk avatar data (one-time per avatar) ...")
        for old in list(cache.glob("frames/*.jpg")) + list(cache.glob("masks/*.png")):
            old.unlink()
        t0 = time.time()
        n, missing = mt.prepare(video, cache)
        t_prep = time.time() - t0
        info_path.write_text(yaml.safe_dump({**wanted, "frames": n, "frames_without_face_reused_neighbor": missing,
                                             "prepare_s": round(t_prep, 1)}, sort_keys=False))

    frames, t_audio, t_gen = mt.generate(cache, audio, out, fps)
    return {"load": t_load, "avatar_prep": t_prep, "audio_features": t_audio, "generate+encode": t_gen}, frames


# ----------------------------------------------------------------------------- LatentSync

def frame_count(path):
    return int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries",
                               "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                              check=True, capture_output=True, text=True).stdout.strip())


def segment_cuts(audio, seg_seconds, fps):
    """Split points for long audio: about every seg_seconds, moved back to the middle of a pause when there is one
    in the preceding half segment, and rounded to whole frames. Returns [(start_s, end_s), ...]."""
    total = audio_duration(audio)
    log = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", str(audio), "-af",
                          "silencedetect=noise=-35dB:d=0.2", "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(l.split("silence_start:")[1]) for l in log.splitlines() if "silence_start:" in l]
    ends = [float(l.split("silence_end:")[1].split("|")[0]) for l in log.splitlines() if "silence_end:" in l]
    mids = [(s + e) / 2 for s, e in zip(starts, ends)]

    cuts, pos = [0.0], 0.0
    while total - pos > seg_seconds * 1.2:  # don't leave a tiny last segment
        target = pos + seg_seconds
        near = [m for m in mids if target - seg_seconds / 2 <= m <= target]
        cut = round((near[-1] if near else target) * fps) / fps
        cuts.append(cut)
        pos = cut
    cuts.append(total)
    return list(zip(cuts[:-1], cuts[1:]))


def pingpong_video(video, cache):
    """Avatar video played forward then backward (2n-2 frames), cached; looping it gives the ping-pong sequence."""
    out = cache / f"pingpong_{file_sha256(video)[:12]}.mp4"
    if not out.exists():
        n = frame_count(video)
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-filter_complex",
                        f"[0:v]split[f][r];[r]reverse,trim=start_frame=1:end_frame={n - 1},setpts=PTS-STARTPTS[b];"
                        "[f][b]concat=n=2:v=1[v]", "-map", "[v]", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", str(out)],
                       check=True)
    return out


def run_latentsync(args, models_dir, lcfg, avatar, video, fps):
    """Same model steps as LatentSync's scripts/inference.py, run per segment of about segment_seconds:
    whole-clip runs keep every frame on the GPU and spill into system RAM on long audio.
    Each segment gets the next stretch of the ping-pong avatar loop, so motion continues across segments.
    Finished segments are kept in <out>_segments/ and skipped when the command is run again (resume)."""
    lcfg = lcfg["latentsync"]
    repo = Path(models_dir) / "LatentSync"
    out = Path(args.out)
    tmp = out.parent / f"{out.stem}_latentsync_tmp"
    seg_dir = out.parent / f"{out.stem}_segments"

    t0 = time.time()
    os.chdir(repo)  # LatentSync loads configs/checkpoints from paths relative to its repo root
    sys.path.insert(0, str(repo))
    import torch
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature

    config = OmegaConf.load(lcfg["unet_config"])
    dtype = torch.float16
    audio_encoder = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cuda",
                                  num_frames=config.data.num_frames, audio_feat_length=config.data.audio_feat_length)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(config.model), lcfg["checkpoint"], device="cpu")
    pipeline = LipsyncPipeline(vae=vae, audio_encoder=audio_encoder, unet=unet.to(dtype=dtype),
                               scheduler=DDIMScheduler.from_pretrained("configs")).to("cuda")
    if lcfg["deepcache"]:
        from DeepCache import DeepCacheSDHelper
        helper = DeepCacheSDHelper(pipe=pipeline)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()
    set_seed(lcfg["seed"])
    t_load = time.time() - t0

    t0 = time.time()
    loop = pingpong_video(video, avatar / "cache" / "latentsync")
    period = frame_count(loop)
    cuts = segment_cuts(args.audio, lcfg["segment_seconds"], fps)
    seg_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    segs = []
    for k, (a, b) in enumerate(cuts):
        seg = seg_dir / f"seg_{k:03d}.mp4"
        segs.append(seg)
        first, n = round(a * fps), round(b * fps) - round(a * fps)
        if seg.exists():
            print(f"[lipsync] segment {k + 1}/{len(cuts)} ({a:.1f}-{b:.1f}s): already done")
            continue
        print(f"[lipsync] segment {k + 1}/{len(cuts)} ({a:.1f}-{b:.1f}s, {n} frames)")
        seg_audio, seg_video, raw = tmp / "audio.wav", tmp / "video.mp4", tmp / "raw.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.audio, "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                        "-acodec", "pcm_s16le", str(seg_audio)], check=True)
        start = first % period  # a few spare frames: LatentSync trims the video to the audio itself
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-stream_loop", "-1", "-i", str(loop), "-vf",
                        f"trim=start_frame={start}:end_frame={start + n + 5},setpts=PTS-STARTPTS",
                        "-frames:v", str(n + 5), "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", str(seg_video)],
                       check=True)
        pipeline(video_path=str(seg_video), audio_path=str(seg_audio), video_out_path=str(raw),
                 num_frames=config.data.num_frames, num_inference_steps=lcfg["inference_steps"],
                 guidance_scale=lcfg["guidance_scale"], weight_dtype=dtype, video_fps=fps,
                 width=config.data.resolution, height=config.data.resolution,
                 mask_image_path=config.data.mask_image_path, temp_dir=str(tmp / "pipeline"))
        # Exactly n frames (LatentSync can return a frame or two fewer), so later segments stay in sync.
        part = seg.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-vf",
                        f"tpad=stop_mode=clone:stop=10,trim=end_frame={n}", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(part)],
                       check=True)
        part.rename(seg)
    t_gen = time.time() - t0

    # Join the segments and put the original speech back (LatentSync itself writes 16 kHz audio).
    t0 = time.time()
    concat = tmp / "segments.txt"
    concat.write_text("".join(f"file '{s}'\n" for s in segs))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat), "-i", args.audio,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-acodec", "aac", "-b:a", "192k", "-shortest",
                    str(out)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    # Keep seg_dir so a re-run that lost lipsync.mp4 can re-join without regenerating.
    return {"load": t_load, f"generate+encode ({len(cuts)} segments)": t_gen, "join": time.time() - t0}, frame_count(out)


def main():
    ap = argparse.ArgumentParser(description="Avatar video + WAV -> lip-synced MP4")
    ap.add_argument("--video", required=True, help="avatar folder (assets/avatars/<name>), prepared with orchestrator.avatar")
    ap.add_argument("--audio", required=True, help="speech .wav")
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--engine", choices=["musetalk", "latentsync"], help="default: lipsync.engine in config.yaml")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    # Both engines chdir into their repo, so make every user path absolute first.
    args.video, args.audio, args.out = (str(Path(p).resolve()) for p in (args.video, args.audio, args.out))

    paths, lcfg = load_config(args.config)
    engine = args.engine or lcfg.get("engine", "musetalk")
    models_dir = Path(paths.get("models", ROOT / "models")).expanduser()
    avatar, video = resolve_avatar(args.video)
    fps = 25
    Path(args.out).resolve().parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    run = run_musetalk if engine == "musetalk" else run_latentsync
    timings, frames = run(args, models_dir, lcfg, avatar, video, fps)
    total = time.time() - t0

    import torch
    dur = audio_duration(args.audio)
    print(f"[lipsync] engine={engine} | audio {dur:.1f}s -> {frames} frames | "
          + " | ".join(f"{k} {v:.1f}s" for k, v in timings.items())
          + f" | total {total:.1f}s | peak VRAM (torch) {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB | -> {args.out}")


if __name__ == "__main__":
    main()
