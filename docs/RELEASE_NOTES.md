# Release notes

Text of the GitHub releases. User-facing changes go under `Unreleased`; before tagging, move them under a
`## <tag>` heading (leaving `Unreleased` empty). The release pipeline checks that and uses the section as
the release body (docs/claude/release-pipeline.md).

## Unreleased

- **Lines that wait long before they play no longer stay silent.** The server closed the connection 5 seconds after a
  line was generated; when the line played minutes later, its audio could be gone. The connection now stays open for
  10 minutes. Lines that wait longer need the plugin update that loads the audio right away.

## 0.0.4.3

- **AMD on Windows: no more crash with a monitor on the integrated graphics.** The wrapper moves from ROCm 7.2.1 to
  ROCm 7.14.0 (torch 2.12.0), picks your graphics card by name and hides the integrated GPU from it. Moving the
  monitor cable is no longer needed. `HIP_VISIBLE_DEVICES`, if you set it, still decides.
- **AMD on Windows: one new download.** The first start of each installed engine after the update rebuilds its Python
  environment once: about 1.5 to 1.7 GB for ROCm and torch, plus the engine's packages. Models are kept.
- **AMD on Windows: Radeon RX 7600 and RX 7700 now use the graphics card** (ROCm) instead of the CPU.
- **AMD on Windows: what was tested.** All engines were tested on a Radeon RX 9070 XT with a monitor on the integrated
  graphics. The RX 9060 XT and the RX 7000 series are untested with this version. If a card does not work, F5 and
  XTTS continue on the CPU with a warning, Qwen and OmniVoice stop with the reason (MOSS and Pocket use the CPU
  anyway). Please report it.
- Own settings in `rocm_windows` from an older `config.json` (wheel URLs) are refused with an explanation.

## 0.0.4.2

- **AMD on Windows: new installations work again.** Since 17 December every new installation on an AMD card
  stopped with `Invalid entry point name in [console_scripts]: "amdclang++"`: the newest version of the
  installer tool `uv` refuses AMD's ROCm packages. The wrapper now always uses a fixed, checksum-verified `uv`,
  also in existing folders; starting the installation again is enough.
- **AMD on Windows: a crashing ROCm runtime is explained.** On some systems with integrated graphics, AMD's ROCm
  crashes as soon as the graphics card is used, and the installation only said "did not complete". The card is now
  tested first. Qwen and OmniVoice stop with the reason and what to do (connect the monitor to the graphics card,
  update the driver); F5, XTTS and MOSS continue on the CPU with a warning.
- **A server that fails to start says why**: the engine's own error, or the exit code when it crashed.
- **A server without voices says so** and links the voice pack. After a first installation by the plugin the
  message is normal: the plugin adds the voices right afterwards.

## 0.0.4.1

- **Remove an engine you no longer use to free disk space.** `GET /engines` lists every engine with
  its installed and active state and the space removing it would free; `POST /engines/<id>/uninstall`
  (loopback only, body `{"confirm":"<id>"}`) deletes its weights, its Python environment when no other
  installed engine shares it, and its response cache. The active engine and shared files (Whisper,
  custom XTTS model, samples) are never touched. Switching back to a removed engine installs it again
  on the next start. Needs plugin support (Echokraut "Engines and disk space..."); `/health` lists the
  feature as `engines`.
- **Docker: one image per engine and hardware variant.** Every image now carries exactly one engine
  (f5, xtts, qwen-0.6b, qwen-1.7b and omnivoice as `-cuda` and `-rocm`, moss and pocket as `-cpu`; 12
  images). `latest` is `omnivoice-cuda`, `latest-rocm` is `omnivoice-rocm`, `latest-cpu` is
  `pocket-cpu`. The old all-in-one tags are gone: see the migration table in the README. An image
  refuses a `F5W_TTS_BACKEND` other than its own and names the image to use instead.
- **The response cache now lives on disk.** Identical lines are kept as files under
  `cache/tts/<engine>/` (Docker: new volume `/data/cache`) instead of in memory, so they survive a
  restart and a wrapper update. `response_cache_minutes = -1` keeps them forever; with the plugin's
  local instance, lines of settings no longer in use are deleted after 30 days without use.
  `response_cache_max_mb` is gone: there is no size limit, a periodic sweep deletes what is older than
  the window. The cache holds generated speech, also of voices sent inline; deleting the folder is
  always safe. Uninstalling an engine deletes its cache folder too.
- **Docker: XTTS weights now stay in the `/data/models` volume.** Up to 0.0.3.x, the XTTS images
  downloaded XTTS-v2 (1.8 GB) into `/root/.cache/huggingface`, outside the volume, so every new
  container downloaded it again. Existing volumes download XTTS once more on the first start after
  the update. The same applied to a server started without the bootstrap. Installs made by the
  Echokraut plugin or the start scripts already kept XTTS in `models/` and download nothing.
