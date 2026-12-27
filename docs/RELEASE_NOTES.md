# Release notes

Text of the GitHub releases. User-facing changes go under `Unreleased`; before tagging, move them under a
`## <tag>` heading (leaving `Unreleased` empty). The release pipeline checks that and uses the section as
the release body (docs/claude/release-pipeline.md).

## Unreleased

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
