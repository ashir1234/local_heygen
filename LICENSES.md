# Licenses

Checked against the official repos and model cards. Not legal advice; re-check when upgrading a model.

| Component | Stage | Code license | Weights license | Commercial use | Notes |
|---|---|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`qwen-tts` 0.1.1, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`) | TTS (primary) | Apache-2.0 | Apache-2.0 (HF model card) | **yes** | Checked 2026-12-16. |
| [IndexTTS-2](https://github.com/index-tts/index-tts) (`IndexTeam/IndexTTS-2`) | TTS (fallback) | bilibili Model Use License | bilibili Model Use License (same text, `LICENSE.txt` in HF repo) | **yes, with conditions** | Royalty-free, but: a separate license is required if you/affiliates have >100M MAU or >RMB 1B annual revenue (s2.2); outputs may not be used to improve other *commercial* AI models (s3.4c); keep the license with any copy; no high-risk uses (s4.2); Chinese law / Shanghai arbitration. Checked 2026-12-16. |
| [flash-attn](https://github.com/Dao-AILab/flash-attention) 2.8.3 | TTS (optional, off by default) | BSD-3-Clause | n/a | **yes** | Installed in `as-tts`; not used by default. |
| MuseTalk | Lip-sync (primary) | to check in Phase 3 | to check in Phase 3 | | |
| LatentSync | Lip-sync (fallback) | to check in Phase 3 | to check in Phase 3 | | |
| CodeFormer | Restore | to check in Phase 4 | to check in Phase 4 | | |
| GFPGAN | Restore (fallback) | to check in Phase 4 | to check in Phase 4 | | |
| InfiniteTalk | Photo mode | to check in Phase 7 | to check in Phase 7 | | |
