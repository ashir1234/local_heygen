# Licenses

Checked against the official repos and model cards. Not legal advice; re-check when upgrading a model.

| Component | Stage | Code license | Weights license | Commercial use | Notes |
|---|---|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`qwen-tts` 0.1.1, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`) | TTS (primary) | Apache-2.0 | Apache-2.0 (HF model card) | **yes** | Checked 2026-12-16. |
| [IndexTTS-2](https://github.com/index-tts/index-tts) (`IndexTeam/IndexTTS-2`) | TTS (fallback) | bilibili Model Use License | bilibili Model Use License (same text, `LICENSE.txt` in HF repo) | **yes, with conditions** | Royalty-free, but: a separate license is required if you/affiliates have >100M MAU or >RMB 1B annual revenue (s2.2); outputs may not be used to improve other *commercial* AI models (s3.4c); keep the license with any copy; no high-risk uses (s4.2); Chinese law / Shanghai arbitration. Checked 2026-12-16. |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1 + CTranslate2 4.9.3 (`large-v3-turbo`, HF `dropbox-dash/faster-whisper-large-v3-turbo` @ `0a363e9`) | TTS (auto-transcribe voice sample) | MIT | MIT (HF model card) | **yes** | Checked 2026-12-16. |
| [OpenCV](https://github.com/opencv/opencv) 5.1 (`opencv-python-headless`) | Avatar prep | Apache-2.0 | n/a | **yes** | |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (`face_detection_yunet_2026may.onnx` @ `48b10fa`) | Avatar prep (face check) | MIT | MIT | **yes** | Checked 2026-12-16. |
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) v1.5 (repo @ `c7513c2`, HF `TMElyralab/MuseTalk`) | Lip-sync (primary) | MIT | MIT (HF model card); README: "available for any purpose, even commercially", but trained partly on HDTF and says to contact the HDTF owner about commercialization | **unclear** | User accepted this for now (2026-12-16). Helper weights: sd-vae-ft-mse (MIT), whisper-tiny (Apache-2.0), DWPose (Apache-2.0), BiSeNet face-parsing (MIT), S3FD (BSD-3, via face-alignment). |
| [LatentSync](https://github.com/bytedance/LatentSync) 1.6 (repo @ `a229c39`, HF `ByteDance/LatentSync-1.6` @ `c42c7e6`) | Lip-sync (fallback) | Apache-2.0 | CreativeML OpenRAIL++-M (HF model card) | **yes, with use restrictions** | OpenRAIL++ allows commercial use but forbids the listed harmful uses (e.g. impersonation/deception without consent, defamation); the restrictions must be passed on to users. Uses InsightFace `buffalo_l` for face detection: InsightFace's pretrained models are **non-commercial research only**, so commercial use of this engine needs a replacement detector or a license from InsightFace. Checked 2026-12-16. |
| CodeFormer | Restore | to check in Phase 4 | to check in Phase 4 | | |
| GFPGAN | Restore (fallback) | to check in Phase 4 | to check in Phase 4 | | |
| InfiniteTalk | Photo mode | to check in Phase 7 | to check in Phase 7 | | |
