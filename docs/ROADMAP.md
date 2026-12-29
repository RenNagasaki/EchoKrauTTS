# EchokrauTTS Roadmap

## M0: F5-TTS wrapper (0.0.0.x)
- [x] F5-TTS worker pool behind NDJSON stdout and streaming HTTP, started by the Echokraut host
- [x] Bootstrap with uv: pinned torch, own venv, model download with progress, instance lock
- [x] XTTS-v2 as second engine, one-click starters per engine
- [x] AGPL-3.0 license, third-party license manifest

## M1: More engines (0.0.1.x - 0.0.3.x)
- [x] MOSS-TTS-Nano (PyTorch and ONNX) with streaming
- [x] Engine register and lazy install: only the active engine is installed, venv groups per engine
- [x] Qwen3-TTS 0.6B and 1.7B, Pocket TTS
- [x] OmniVoice with selectable step count
- [x] AMD on Windows (rocm_win) for XTTS, F5 and OmniVoice
- [x] `engines.json` as the engine list the plugin reads (ratings, order = dropdown order)

## M2: Disk and deployment (0.0.4.x)
- [x] Engine uninstall (`GET /engines`, `POST /engines/<id>/uninstall`)
- [x] One Docker image per engine and hardware variant
- [x] Response cache on disk
- [x] GitLab release pipeline (release-build, manual github-release and plugin-bump)
- [x] Full-history GitHub mirror

## M3: Install test along the plugin path
- [ ] Windows CI install test the way the plugin installs: EchokrautLocalInstaller -> `uv --no-project bootstrap.py` (not `install_win.ps1`); per engine `ready` event and one `/tts`
- [ ] Linux CI install job: `launch_linux.sh` with args file -> `install_linux.sh`; per engine `ready` event and one `/tts`

## Backlog
- Qwen: missing sentence-final intonation and wrong word stress ("Ruinen" spoken as "Ruh-Inen"); check whether it changed with one chunk per line instead of sentence chunks, A/B listening test
- Qwen: variation between generations of the same line; try temperature 0.5 with a listening test
- Qwen: measure the in-game FPS drop while generating (93 % GPU load vs. 26 % with XTTS); sharpen the `engines.json` description by the result
- Qwen on AMD (ROCm Linux and rocm_win): CUDA graph capture under HIP, needs a tester with AMD hardware
- MOSS: German finetune pilot with many speakers (MLS German, filtered HUI, part of LibriTTS-R); the first runs sounded German but stopped cloning the reference voice; verdict on the many-speaker run open, then ONNX export
- MOSS: optionally switch `moss_model` to `OpenMOSS-Team/MOSS-TTS-Nano-100M` (the old name only resolves through a HuggingFace redirect)
- AMD on Windows: move from ROCm 7.2.1 / torch 2.9.1 to ROCm 7.14.0 / torch 2.12.0, torchaudio 2.11.0, torchvision 0.27.0 (index `repo.amd.com/rocm/whl-multi-arch`, one `device-gfx…` extra per card: 1100, 1101, 1102, 1200, 1201; cp312 Windows wheels exist). Fixes the native crash with a display on the integrated graphics. Pick the HIP device by name and mask the others, 7.14 still crashes on the integrated one. Keep uv < 0.14 (same `amdclang++` wheel name). Existing AMD installs rebuild their venv once. Before the release: tester run with all engines (RX 9060 XT, RX 9070 XT with integrated graphics), so far only OmniVoice on one RX 9070 XT is proven
- Response cache: `test_failing_replace_serves_the_full_pcm_and_warns_once` fails in about 1 of 6 runs (the second request gets the first one's audio when the cache file cannot be written; seen before 2026-12-30 too); find out whether the test or the cache has the race
