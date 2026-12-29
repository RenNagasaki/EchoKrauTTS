# AMD Windows install hotfix: uv pin, GPU probe, exit code, samples warning

Implementation plan: [2026-12-29-amd-windows-install-hotfix](../plans/2026-12-29-amd-windows-install-hotfix.md)

## Goal

A fresh install on Windows with an AMD card works again, and when the GPU runtime itself is broken the user
reads what is wrong and what to do instead of "install did not complete". Target release: 0.0.4.2.

## Starting point

User report of 2026-12-29 (RX 9070 XT plus enabled integrated graphics, OmniVoice), checked against code and upstream:

- **uv is not pinned.** `bootstrap.py` (`UV_RELEASE`), `install_win.ps1`, `install_linux.sh` and the plugin's C#
  installer fetch `releases/latest`. uv 0.14.0 (2026-12-17) rejects wheels with invalid console script names and
  has no opt-out; AMD's `rocm_sdk_core` 7.2.1 declares `amdclang++` (read from the wheel; 7.14.0 and 7.14.1 too).
  Upstream: ROCm/TheRock#10863, the Windows fix is only a draft PR (#10995).
- **ROCm 7.2.1 crashes natively** (`amdhip64_7.dll`, 0xC0000005) on the first HIP call, apparently when integrated
  graphics drive a display (ROCm/TheRock#9992, AMD's statement). Device masking does not help on 7.2.1; AMD's
  workaround is to connect the monitor to the discrete card. A native crash kills the process, so the CPU
  fallback in `Engine.start` (an `except`) never runs.
- **The server's death before `ready` is silent**: `step_serve` returns the exit code, nothing is emitted.
- **An empty samples folder is silent**: natively the plugin installs the voices (decision 2026-09-10), a server
  started by hand reports ready and has no voice.

## Scope

- Pin uv to 0.13.17 with SHA256 check in a versioned folder; bootstrap, both starters, Docker builder.
- GPU probe in its own process on `rocm_win`, before the first engine import and before the model download.
- Fatal event with the exit code when the server ends with an error before `ready`, and with the real reason when the
  engine fails to start; the exit code also in the model download failure.
- Warning at server start when the samples folder holds no audio, with the voice pack link.
- Roadmap backlog entry for ROCm 7.14 (release 2).

## Out of scope

- ROCm 7.14 / torch 2.12, wheel index per GPU generation, choosing a HIP device by name (release 2).
- Plugin repo: uv pin in `EchokrautLocalInstaller`, wizard button, overlapping error text (separate session).
- Downloading the voice pack in a native install (the plugin owns it).
- Tagging, releasing, pushing.

## Acceptance criteria

- [x] With `.uv/uv(.exe)` of any version present and an `uv` marker set, the bootstrap still fetches uv 0.13.17 into
      `.uv/0.13.17/` and uses only that one; a uv on PATH is reused only when it reports exactly 0.13.17.
- [x] A download whose SHA256 differs is deleted and never extracted. The bootstrap ends in a localized fatal event, the
      two starters in a plain English error and a non-zero exit code (they have neither NDJSON nor i18n).
- [x] Bootstrap, `install_win.ps1`, `install_linux.sh` and `Dockerfile` name the same uv version, and both starters
      the same checksums as the bootstrap (test).
- [x] Reproduced with the real binaries: uv 0.14.0 rejects AMD's `rocm_sdk_core` 7.2.1 wheel, uv 0.13.17 installs it.
- [x] On `rocm_win` a crashing probe stops Qwen and OmniVoice with a localized fatal text before the engine import
      check and before the model download: monitor hint and exit code for a native crash, the actual error otherwise.
- [x] On `rocm_win` a crashing probe lets F5, XTTS and MOSS continue on the CPU with a warning that names the
      slowness and Pocket/MOSS as faster choices; engine check, model download and server all run with the GPU hidden,
      also with `moss_device=cuda` (shown with fakes).
- [x] No probe runs on any other detection backend, nor for Pocket on `rocm_win`.
- [x] A server that exits non-zero before `ready` yields exactly one fatal event with the exit code; none when the
      server already sent its own fatal event, exited 0, or had been ready.
- [x] A failing engine start sends its own reason as the one fatal event.
- [x] A server start without any audio in the samples folder logs one warning with the voice pack link; none when
      there is a voice.
- [x] Every new text exists in en, de, fr and ja.
- [x] `docs/RELEASE_NOTES.md` has the user-facing items under `Unreleased`, `docs/ROADMAP.md` the ROCm 7.14 backlog entry.
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` is green, and so is `test_bootstrap_rocm_windows.py`, which verify skips on macOS.

## Post-merge checks

- Before the tag: install OmniVoice on the Windows test PC with forced `gpu_backend=rocm_win` and an existing
  `.uv/uv.exe` 0.14.0. Expected: the ROCm wheels install, then the probe stops with the new text (no AMD card there).
- Same PC: a probe that hangs returns after its timeout although the venv's `python.exe` is only a launcher.
- Not checkable without AMD hardware: the probe on a real crash and a normal start on an RX 9000 card (tester).

## Open questions

None.
