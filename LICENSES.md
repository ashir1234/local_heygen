# Licenses

Checked against the official repos and model cards. Not legal advice; re-check when upgrading a model.

| Component | Stage | Code license | Weights license | Commercial use | Notes |
|---|---|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`qwen-tts` 0.1.1, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`) | TTS (primary) | Apache-2.0 | Apache-2.0 (HF model card) | **yes** | Checked 2026-12-16. |
| [IndexTTS-2](https://github.com/index-tts/index-tts) (`IndexTeam/IndexTTS-2`) | TTS (fallback) | bilibili Model Use License | bilibili Model Use License (same text, `LICENSE.txt` in HF repo) | **yes, with conditions** | Royalty-free, but: a separate license is required if you/affiliates have >100M MAU or >RMB 1B annual revenue (s2.2); outputs may not be used to improve other *commercial* AI models (s3.4c); keep the license with any copy; no high-risk uses (s4.2); Chinese law / Shanghai arbitration. Checked 2026-12-16. |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1 + CTranslate2 4.9.3 (`large-v3-turbo`, HF `dropbox-dash/faster-whisper-large-v3-turbo` @ `0a363e9`) | TTS (auto-transcribe voice sample) | MIT | MIT (HF model card) | **yes** | Checked 2026-12-16. |
| [OpenCV](https://github.com/opencv/opencv) 5.1 (`opencv-python-headless`) | Avatar prep | Apache-2.0 | n/a | **yes** | |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (`face_detection_yunet_2026may.onnx` @ `48b10fa`) | Avatar prep (face check) | MIT | MIT | **yes** | Checked 2026-12-16. |
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) | Lip-sync (primary) | MIT | "available for any purpose, even commercially", but trained partly on HDTF; README says to contact the HDTF owner about commercialization | **unclear** | Preliminary (README, 2026-12-16); full check in Phase 3. |
| LatentSync | Lip-sync (fallback) | to check in Phase 3 | to check in Phase 3 | | |
| CodeFormer | Restore | to check in Phase 4 | to check in Phase 4 | | |
| GFPGAN | Restore (fallback) | to check in Phase 4 | to check in Phase 4 | | |
| InfiniteTalk | Photo mode | to check in Phase 7 | to check in Phase 7 | | |
