# Bootstrap: Download-Fortschritt (`src/progress.py`)
Aus `wrapper/bootstrap/CLAUDE.md` verschoben (2026-12-30, Budget).

## Download progress (per-file bars)
- The bootstrap "model" step (5/6) downloads all F5 checkpoints + XTTS-v2 as sub-processes whose
  stdout NDJSON is forwarded live. `src/progress.py` gives each individual file its own animated bar
  by hooking `tqdm` (see project layout). **Ordering is load-bearing:** huggingface_hub/coqui bind
  their `tqdm` reference at *import* time, so `patched_downloads()` must wrap the FIRST import of
  those libs — which works only because `download_all`/`download_model` import them lazily *inside*
  the `with mp.patch():` block. Patch ONCE around the whole `download_all` loop (not per language):
  HF's `class tqdm(old_tqdm)` is defined once on first import, so re-patching per language would bind
  all later languages to the first one's label — the per-language label instead comes from
  `ModelProgress.stage()` mutating shared state the subclass reads at emit time.
- **Force-enable on non-tty:** coqui creates bars with tqdm's default `disable=None`, which
  auto-disables on the piped (non-tty) bootstrap stdout → `n` never advances → no progress. The
  subclass forces `disable=False` when it's `None`, but respects an explicit `True/False` (HF's
  globally-disabled case). Only *byte* bars (`unit` contains `b`) are reported; iteration/file-count
  bars are ignored. Reporting is throttled to ~3% (+ a final 100%) and never re-emits a lower/equal
  percent. A failing `emit` is swallowed so progress can never break a download.
- **Live-verified (2026-07-03)** against the real huggingface_hub AND coqui in the venv: HF's
  `class tqdm(old_tqdm)` and coqui's `from tqdm import tqdm` both end up with `_NdjsonTqdm` in their
  MRO, emit 0→100 per file, and the original tqdm is restored on context exit. Unit tests
  (`test_progress.py`, 11 tests) drive the subclass against a fake base so no real tqdm is needed.
