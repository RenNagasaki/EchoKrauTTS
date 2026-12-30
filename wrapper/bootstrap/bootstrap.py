"""Plug-and-play bootstrap for the F5-TTS wrapper (SPEC §3).

Idempotent, fixed 6-step sequence. Each step announces itself and its completion
as NDJSON ``progress`` events on stdout so the host can render "Step X/6 …".
Steps already done (markers in ``<wrapper>/.state``) are reported as ``skipped``.

Steps:
  1. Obtain ``uv``         → <wrapper>/.uv/<version>
  2. Pin Python            → uv python install <version>
  3. Detect GPU backend    → cache to .state/detection.json
  4. venv + dependencies   → torch from backend index, then project deps
  5. Preload F5-TTS model  → into <wrapper>/models (HF cache)
  6. Start the server      → uvicorn on host:port, emits the ``ready`` event

This script must run on the *initial* interpreter (system or uv-managed) and
therefore imports only the standard library plus the wrapper's light, pure
modules (``ndjson``, ``config``, ``gpu_detect``, ``procutil``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

# Make the wrapper's ``src`` package importable regardless of cwd.
WRAPPER_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WRAPPER_ROOT))

from src import engines, gpu_detect, i18n, install_state, instance, ndjson, procutil, response_cache, torch_compat  # noqa: E402
from src import config as config_mod  # noqa: E402
from src.config import load_config  # noqa: E402

TOTAL_STEPS = 6
STATE_DIR = WRAPPER_ROOT / ".state"
UV_DIR = WRAPPER_ROOT / ".uv"
VENV_DIR = install_state.venv_dir(WRAPPER_ROOT, engines.CLASSIC_GROUP)


def _env_dir(group: str = engines.CLASSIC_GROUP) -> Path:
    """The venv of a group (``install_state.venv_dir``); ``VENV_DIR`` stays the
    classic one so tests can redirect it on its own."""
    return VENV_DIR if group == engines.CLASSIC_GROUP else install_state.venv_dir(WRAPPER_ROOT, group)

# uv >= 0.14 refuses AMD's rocm_sdk_core wheels (console script "amdclang++"), no opt-out.
# Same version and checksums in install_win.ps1, install_linux.sh and the Dockerfile.
UV_VERSION = "0.13.17"
UV_RELEASE = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}"
UV_ASSETS = {
    "win": (
        "uv-x86_64-pc-windows-msvc.zip", "uv.exe",
        "36f0b1614657755db8782842a627bc56f293a6275cfc5d14fa2d62b215646a55",
    ),
    "linux": (
        "uv-x86_64-unknown-linux-gnu.tar.gz", "uv",
        "aed32e5d7f83da8d91dc5cd266791282eb2c4d0393ae825d26786d1cf72ac55c",
    ),
}


class FatalError(Exception):
    """Unrecoverable bootstrap failure → NDJSON error(fatal) + non-zero exit."""

    @property
    def message(self) -> str:
        """The text as raised: an ``i18n.Text`` keeps its key, ``str(exc)`` would drop it."""
        return self.args[0] if len(self.args) == 1 and isinstance(self.args[0], str) else str(self)


# Keep the job-object handle alive for the whole bootstrap lifetime; if it is
# garbage-collected the job closes early and kills everything prematurely.
_JOB_HANDLE = None


def _install_kill_on_close_job() -> None:
    """Bind this process (and all descendants) to a Windows job that is killed
    when the bootstrap dies — for ANY reason: Ctrl+C, console window closed,
    taskkill, crash. This is the robust way to guarantee the server (and its
    VRAM) can never be orphaned; the cross-platform parent-PID watchdog (in the
    server) proved unreliable on Windows due to the python launcher stub and PID
    reuse. No-op on non-Windows (the watchdog covers Linux)."""
    global _JOB_HANDLE
    if not procutil.IS_WINDOWS:
        return
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectExtendedLimitInformation = 9

    # CRITICAL on x64: declare HANDLE returns/args, else ctypes assumes 32-bit
    # int and truncates the job handle → every later job call fails silently.
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD
    ]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.GetCurrentProcess.restype = wintypes.HANDLE

    class BASIC(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IO(ctypes.Structure):
        _fields_ = [(f"c{i}", ctypes.c_ulonglong) for i in range(6)]

    class EXT(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BASIC),
            ("IoInfo", IO),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    try:
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return
        info = EXT()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(
            job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            return
        if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            # Already in a non-nestable job, or access denied → rely on watchdog.
            ndjson.log("orphan protection: job assignment failed, using watchdog", "warning")
            return
        _JOB_HANDLE = job  # keep handle open for the process lifetime
        ndjson.log("orphan protection: kill-on-close job active")
    except OSError as exc:
        ndjson.log(f"orphan protection: job setup failed ({exc}), using watchdog", "warning")
        return


# ----------------------------------------------------------------- ownership
# Held for the bootstrap's whole life, serving included (module global so it is
# never garbage-collected and released early). See src/instance.py for the
# tester log that made this necessary.
_INSTANCE_LOCK = instance.InstanceLock(STATE_DIR)


def _claim_install_folder() -> None:
    """Become the only bootstrap in this folder, then clear out what an earlier
    one left running. A second bootstrap used to go straight to ``uv venv
    --clear`` on a venv the first was still installing into, and wrecked it."""
    try:
        stopped = instance.take_over(_INSTANCE_LOCK, instance.terminate)
    except TimeoutError as exc:
        raise FatalError(i18n.t("boot.takeover_failed", pid=exc.args[0])) from exc
    if stopped is not None:
        ndjson.log(
            i18n.t("boot.took_over", pid=stopped),
            level="warning",
        )
    _stop_stale_processes()


def _stop_stale_processes(wait: float = 10.0) -> None:
    """Stop everything still running from our venv or our uv.

    Safe only because we hold the instance lock: no other bootstrap owns this
    folder, so whatever runs from it is a leftover — an orphaned server, the
    ``uv`` of a killed install. On Windows those are exactly what keeps
    ``.venv\\Scripts`` undeletable. Never raises: a failed sweep leaves the
    retry loop in ``_create_venv`` to do what it did before.
    """
    try:
        pids = instance.stale_processes(
            instance.list_processes(),
            [*(_env_dir(g) for g in engines.GROUPS), UV_DIR], os.getpid()
        )
        if not pids:
            return
        ndjson.log(
            i18n.t("boot.stale_stopped", count=len(pids), pids=", ".join(map(str, pids))),
            level="warning",
        )
        for pid in pids:
            instance.terminate(pid)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            alive = {p.pid for p in instance.list_processes()}
            if not alive.intersection(pids):
                return
            time.sleep(0.25)
    except Exception as exc:  # noqa: BLE001 — best effort, see docstring
        ndjson.log(i18n.t("boot.stale_failed", error=exc), level="warning")


def _purge_trash(config) -> None:
    """Delete what an interrupted engine uninstall left in its trash folders.

    Runs after ``_claim_install_folder``, so nothing from this folder still holds
    a file open. Never fatal: a leftover only costs disk space until next time.
    """
    stayed: list[Path] = []
    try:
        for root in install_state.trash_roots(config, WRAPPER_ROOT):
            stayed += install_state.purge_trash(root)
    except Exception as exc:  # noqa: BLE001 - best effort, see docstring
        ndjson.log(f"trash purge failed: {exc}", level="warning")
        return
    if stayed:
        ndjson.log(
            f"trash purge: {len(stayed)} entries stayed ({', '.join(str(p) for p in stayed)})",
            level="warning",
        )


# --------------------------------------------------------------------- state
def _marker(name: str) -> Path:
    return install_state.marker_path(STATE_DIR, name)


def _step_name(marker: str) -> str:
    return marker[: -len(install_state.DONE_SUFFIX)]


def _is_done(name: str) -> bool:
    return _marker(name).exists()


def _clear_done(name: str) -> None:
    _marker(name).unlink(missing_ok=True)


def _deps_marker(group: str) -> str:
    return _step_name(install_state.deps_marker(group))


def _engine_marker(engine_id: str) -> str:
    return _step_name(install_state.engine_marker(engine_id))


def _model_marker(spec: "engines.EngineSpec", language: str, config=None) -> str:
    return _step_name(install_state.model_marker(spec, language, config))


def _clear_model_markers(spec: "engines.EngineSpec") -> None:
    for marker in STATE_DIR.glob(install_state.model_marker_glob(spec)):
        marker.unlink(missing_ok=True)


LEGACY_ENGINES = ("f5", "xtts", "moss")


def _migrate_legacy_markers(config) -> None:
    """Translate the markers of the install-everything era (before 2026-11-12).

    ``deps.done`` meant "the one venv holds every engine", ``model.done`` "every
    engine's weights and every F5 language are on disk". Both are rewritten into
    the per-group/per-engine markers they imply, so an existing install neither
    rebuilds nor re-downloads. They are only evidence of a FINISHED install, as
    always: ``step_deps`` still verifies every engine it now believes installed,
    and repairs (and re-checks the weights of) whichever does not import — which
    covers an old install from before an engine existed.
    """
    # Exactly the engines the install-everything era installed — NOT whatever
    # the classic group holds today: an engine added since (Pocket) was never on
    # those machines, and claiming its weights would start it without a model.
    classic = [engines.spec_for(e) for e in LEGACY_ENGINES]
    if _is_done("deps"):
        _mark_done(_deps_marker(engines.CLASSIC_GROUP))
        for spec in classic:
            _mark_done(_engine_marker(spec.id))
        _clear_done("deps")
    if _is_done("model"):
        for spec in classic:
            if spec.per_language:
                for language in config.languages:
                    _mark_done(_model_marker(spec, language))
            else:
                _mark_done(_model_marker(spec, ""))
        _clear_done("model")


def _foundation_problem(group: str, config, torch_version: str) -> str | None:
    """What is wrong with the venv of ``group`` itself, or None.

    The foundation is what no engine install can fix — a wrong torch (or one
    that drags FFmpeg back in via torchcodec), a transformers outside the
    group's pin. Such a venv has to be rebuilt. Never raises: every failure here
    means "fix it", and a surprise from the probe must not abort the bootstrap
    that would have done the fixing.
    """
    py = _venv_python(group)
    if not py.exists():
        return "venv missing"
    return _problem_of(_verify_foundation, str(py), config, torch_version, group)


def _engine_problem(engine_id: str, py: str, config) -> str | None:
    """What is wrong with one installed engine, or None. Never raises.

    A missing or broken engine is repaired IN PLACE — installing a package costs
    megabytes where a rebuild costs a multi-gigabyte torch download and has to
    delete a directory a just-stopped server may still hold open (the first
    0.0.1.0 upgrade died exactly there).
    """
    return _problem_of(ENGINE_VERIFIERS[engine_id], py, config)


def _problem_of(check, *args) -> str | None:
    """Run a raising ``_verify_*`` check and turn its failure into a short reason."""
    try:
        check(*args)
    except FatalError as exc:
        return str(exc).split(".")[0]
    except OSError as exc:  # venv present but unusable (permissions, half-deleted)
        return f"venv not executable: {exc}"
    return None


def _mark_done(name: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    _marker(name).write_text("ok", encoding="utf-8")


# ----------------------------------------------------------------- download
def _download(url: str, dest: Path, index: int, step: str, message: str) -> None:
    """Download ``url`` to ``dest`` emitting periodic percent progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_pct = -5

    def hook(blocks: int, block_size: int, total: int) -> None:
        nonlocal last_pct
        if total > 0:
            pct = min(100, int(blocks * block_size * 100 / total))
            if pct - last_pct >= 5:
                last_pct = pct
                ndjson.progress(index, TOTAL_STEPS, step, message, percent=pct)

    try:
        urllib.request.urlretrieve(url, dest, reporthook=hook)  # noqa: S310 (HTTPS)
    except OSError as exc:
        raise FatalError(i18n.t("boot.download_failed", url=url, error=exc)) from exc


# ------------------------------------------------------------- platform bits
def _platform_key() -> str:
    if sys.platform.startswith("win"):
        return "win"
    if sys.platform.startswith("linux"):
        return "linux"
    raise FatalError(i18n.t("boot.unsupported_platform", platform=sys.platform))


def _uv_path() -> Path:
    """The pinned uv, in a folder named after its version.

    Not ``.uv/uv(.exe)``: that is where the plugin's installer puts whatever uv
    is current, and on Windows it is the running parent of this very process, so
    it could not be replaced. It launches us and is otherwise left alone.
    """
    return UV_DIR / UV_VERSION / UV_ASSETS[_platform_key()][1]


def _venv_python(group: str = engines.CLASSIC_GROUP) -> Path:
    venv = _env_dir(group)
    if _platform_key() == "win":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _run_uv(args: list[str], index: int, step: str) -> None:
    cmd = [str(_uv_path()), *args]
    proc = procutil.run(cmd, timeout=None)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        raise FatalError(f"uv {' '.join(args[:2])} failed: {' | '.join(tail)}")


# --------------------------------------------------------------------- steps
def _uv_version(binary: Path) -> str:
    """What ``binary --version`` reports ("0.13.17"), empty when it does not run."""
    words = (procutil.try_run([str(binary), "--version"], timeout=30) or "").split()
    return words[1] if len(words) > 1 and words[0] == "uv" else ""


def _place_uv(source: Path) -> None:
    """Move a complete uv binary to its pinned path; the path never holds half a file."""
    target = _uv_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if _platform_key() != "win":
        os.chmod(source, 0o755)
    for attempt in range(1, 6):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            # A virus scanner reads the fresh .exe for a moment.
            if attempt == 5:
                raise
            time.sleep(0.5 * attempt)


def _extract_uv(archive: Path, inner: str, folder: Path) -> Path:
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(folder)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(folder)  # noqa: S202 (checksum verified)
    # The Linux tarball nests the binary in a sub-directory.
    return next(p for p in folder.rglob(inner) if p.is_file())


def step_uv() -> None:
    index, step = 1, "uv"
    if _uv_path().exists():
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.uv_present"), skipped=True)
        return
    asset, inner, sha256 = UV_ASSETS[_platform_key()]
    UV_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=UV_DIR, ignore_cleanup_errors=True) as tmp:
        on_path = shutil.which("uv")
        if on_path:
            candidate = Path(tmp) / inner
            try:
                shutil.copy2(on_path, candidate)
            except OSError as exc:
                ndjson.log(f"uv on PATH not usable: {exc}")
            # The copy is asked, not the original: a PATH entry can be a shim
            # that only works in its own folder.
            if _uv_version(candidate) == UV_VERSION:
                _place_uv(candidate)
                ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.uv_from_path"), done=True)
                return

        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.uv_fetching"))
        archive = Path(tmp) / asset
        url = f"{UV_RELEASE}/{asset}"
        _download(url, archive, index, step, i18n.t("step.uv_downloading"))
        found = hashlib.sha256(archive.read_bytes()).hexdigest()
        if found != sha256:
            raise FatalError(i18n.t("boot.checksum_failed", url=url, expected=sha256, found=found))
        _place_uv(_extract_uv(archive, inner, Path(tmp) / "extracted"))
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.uv_installed"), done=True)


def step_python(version: str) -> None:
    index, step = 2, "python"
    if _is_done(step):
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.python_present", version=version), skipped=True)
        return
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.python_installing", version=version))
    _run_uv(["python", "install", version], index, step)
    _mark_done(step)
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.python_ready", version=version), done=True)


def step_detect(config) -> gpu_detect.Detection:
    index, step = 3, "detect"
    cache = install_state.detection_path(STATE_DIR)
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.detecting"))
    det = gpu_detect.detect_backend(config)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps(
            {
                "backend": det.backend,
                "device": det.device,
                "torch_index_url": det.torch_index_url,
                "extra_packages": det.extra_packages,
                "max_workers_hint": det.max_workers_hint,
                "detail": det.detail,
            }
        ),
        encoding="utf-8",
    )
    ndjson.progress(index, TOTAL_STEPS, step, det.detail, done=True)
    return det


def _create_venv(
    python_version: str, index: int, step: str, attempts: int = 8, target: Path = VENV_DIR
) -> None:
    r"""Create (or replace) the venv, tolerating a directory Windows still holds.

    ``--clear`` replaces any pre-existing venv — e.g. one an earlier ``uv run``
    accidentally synced from pyproject — instead of failing "already exists".

    The retries are not defensive padding. On Windows a directory cannot be
    removed while any file in it is open, and the two things most likely to hold
    ``.venv/Scripts/python.exe`` are the server that was running a second ago and
    the verification subprocesses this very step just ran. A real 0.0.1.0 upgrade
    died exactly here: ``failed to remove directory .venv\Scripts: Zugriff
    verweigert (os error 5)`` — and it left the install broken, because the venv
    was already partly gone. Waiting a few seconds costs nothing when the handle
    is about to be released, and when it is not, the final message says what to
    do instead of quoting an errno.
    """
    # MEASURED, not guessed: a first attempt failed 50 ms in and five tries over
    # ~16 s did not outlast the holder, while the very same command succeeded in
    # 0.145 s once more time had passed. Whatever holds it — a server unloading
    # CUDA, an antivirus scanner walking the freshly written files — takes longer
    # than a handful of seconds. Eight attempts stretch to roughly a minute,
    # which costs nothing when the handle is already free (the first try
    # succeeds) and saves a broken installation when it is not.
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            _run_uv(["venv", str(target), "--clear", "--python", python_version], index, step)
            return
        except FatalError as exc:
            locked = "os error 5" in str(exc) or "Zugriff verweigert" in str(exc)                 or "Access is denied" in str(exc) or "being used by another process" in str(exc)
            if not locked or attempt == attempts:
                if locked:
                    raise FatalError(i18n.t("boot.venv_locked", error=exc)) from exc
                raise
            # Says what is happening NOW (waiting), not what is about to
            # happen — the previous wording announced the next attempt before
            # sleeping, which read like it had already started and made the
            # gaps in the log look like hangs.
            ndjson.progress(
                index, TOTAL_STEPS, step,
                i18n.t("step.venv_locked_wait", delay=f"{delay:.0f}", attempt=attempt, attempts=attempts),
            )
            time.sleep(delay)
            # Something may have started from the venv since the claim (a
            # verification subprocess of this very step, a server a host just
            # launched) — we own the folder, so it goes.
            _stop_stale_processes()
            delay *= 1.5


def _torch_marker(group: str) -> str:
    """The last torch install of ``group`` ran to its end (rocm_win only).

    Package metadata does not prove that every file was written, and a GPU check
    on half-installed kernels would blame the graphics card on every start.
    """
    return f"torch-{group}"


def _torch_requirements(config, det) -> list[str]:
    return det.torch_packages or [
        f"torch=={det.torch_version or config.torch_version}",
        f"torchaudio=={det.torchaudio_version or config.torchaudio_version}",
    ]


def _install_torch(
    config, det, py: str, group: str, index: int, step: str, percent: int, reinstall: bool = False
) -> None:
    """Install (or put back) the pinned torch from the backend's index."""
    if det.torch_packages:
        _clear_done(_torch_marker(group))
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.torch", backend=det.backend), percent=percent)
    _run_uv(
        ["pip", "install", "--python", py, *(["--reinstall"] if reinstall else []),
         *_torch_requirements(config, det), "--index-url", det.torch_index_url],
        index, step,
    )
    if det.torch_packages:
        _mark_done(_torch_marker(group))


def _install_engines(
    config, det, py: str, engine_ids: list[str], index: int, step: str, group: str | None = None
) -> None:
    """Install torch + the given engines into an EXISTING venv.

    One sequence for the fresh install AND the in-place addition of an engine —
    the order is load-bearing (engines before the torch re-pin), and a second
    copy of it would drift the first time somebody touched one of them. Only the
    engines asked for are installed (lazy install, 2026-11-12): a switch to
    another engine is a restart that installs that one.
    """
    group = group or engines.spec_for(engine_ids[0]).group
    _install_torch(config, det, py, group, index, step, percent=10)

    # The wrapper itself (fastapi, uvicorn, soundfile, …) plus transformers inside
    # the group's pin. transformers is installed explicitly, not left to an
    # engine: MOSS needs it but does not declare it (installed --no-deps), and
    # /asr-check needs it under every engine. The pin rides along with EVERY
    # engine install below, so a later addition cannot move it either.
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.wrapper_deps"), percent=30)
    _run_uv(
        ["pip", "install", "--python", py, str(WRAPPER_ROOT), _group_transformers(config, group)],
        index, step,
    )

    # Every engine goes in BEFORE the re-pin below, on purpose: their deps can
    # move torch (MOSS declares torch==2.7.0, f5-tts drags torchcodec), and the
    # re-pin is what puts it back. Installed after, any drift would survive.
    for engine_id in engine_ids:
        name = engines.spec_for(engine_id).name
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.installing", name=name), percent=50)
        ENGINE_INSTALLERS[engine_id](config, py, index, step)

    # Re-pin torch to undo any bump from the engine install, then drop the
    # unused torchcodec (audio loads via torchaudio.load → soundfile on the
    # pinned 2.7.x; torchcodec would re-introduce the FFmpeg requirement).
    _install_torch(config, det, py, group, index, step, percent=75)
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.torchcodec_remove"), percent=85)
    procutil.run([str(_uv_path()), "pip", "uninstall", "--python", py, "torchcodec"])

    for extra in det.extra_packages:
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.installing", name=extra), percent=90)
        # The torch pin travels WITH the extra. `torch-directml` declares
        # `torch==2.4.1`, so installed on its own it just moved torch and the
        # verification below failed the install (every released version, every
        # AMD/Windows machine). With the pin in the same resolution the extra
        # either agrees with the venv or the install fails HERE, where the
        # message names the package that disagreed. The backend index comes
        # along as an EXTRA index: the extras themselves live on PyPI, which
        # `--index-url` would replace outright.
        _run_uv(
            ["pip", "install", "--python", py, extra, *_torch_requirements(config, det),
             "--extra-index-url", det.torch_index_url],
            index, step,
        )


def _install_f5(config, py: str, index: int, step: str) -> None:
    # The datasets floor rides along in the SAME resolution as the transformers
    # pin: f5-tts leaves `datasets` unconstrained, and a pre-2.16 pick installs
    # fine and then dies on `import f5_tts.api` with a pyarrow AttributeError
    # (see config.datasets_constraint).
    _run_uv(
        ["pip", "install", "--python", py, "f5-tts",
         config.transformers_constraint, config.datasets_constraint],
        index, step,
    )


def _install_xtts(config, py: str, index: int, step: str) -> None:
    # The maintained coqui-tts fork. Its own `transformers>=4.57` has no upper
    # bound and would pull a 5.x that crashes XTTS at model-load
    # (`isin_mps_friendly`), hence the pin in the same resolution. `six` is
    # imported by coqui (TTS/tts/utils/text/punctuation.py) but not declared —
    # it used to arrive through f5-tts, so an XTTS-only venv lacked it (found by
    # the Windows install test, 2026-11-12).
    _run_uv(
        ["pip", "install", "--python", py, "coqui-tts", "six", config.transformers_constraint],
        index, step,
    )


def _install_qwen(config, py: str, index: int, step: str) -> None:
    # faster-qwen3-tts (CUDA graphs) with ITS transformers pin in the same
    # resolution — the group's reason to exist: >= 5.15.1 (qwen-tts-hf), and 5.22
    # breaks the tokenizer encoder, hence exact.
    _install_group_packages(config, engines.QWEN_GROUP, py, index, step)


def _install_omnivoice(config, py: str, index: int, step: str) -> None:
    # omnivoice with its exact transformers 5 pin in one resolution (spike
    # 2026-12-03); the torch re-pin of step_deps follows as for every engine.
    _install_group_packages(config, engines.OMNIVOICE_GROUP, py, index, step)


def _install_group_packages(config, group: str, py: str, index: int, step: str) -> None:
    """One ``uv pip install`` of the group's packages plus its transformers pin."""
    spec = _group_install(config, group) or {}
    _run_uv(
        ["pip", "install", "--python", py,
         *[str(p) for p in spec.get("packages") or []], _group_transformers(config, group)],
        index, step,
    )


def _install_pocket(config, py: str, index: int, step: str) -> None:
    # Kyutai's package; needs no transformers, and the classic pin rides along
    # so its resolution cannot move it.
    _run_uv(
        ["pip", "install", "--python", py,
         *[str(p) for p in (config.pocket_install or {}).get("packages") or []],
         config.transformers_constraint],
        index, step,
    )


_GROUP_INSTALL_FIELDS = {
    engines.QWEN_GROUP: "qwen_install",
    engines.OMNIVOICE_GROUP: "omnivoice_install",
}
"""Groups with their own install spec (``packages`` + exact ``transformers``);
every other group is classic and carries ``config.transformers_constraint``."""


def _group_install(config, group: str) -> dict | None:
    """The install spec of ``group``, or None for the classic group."""
    field_name = _GROUP_INSTALL_FIELDS.get(group)
    return (getattr(config, field_name) or {}) if field_name else None


def _group_transformers(config, group: str) -> str:
    """The transformers requirement every install into ``group`` carries."""
    spec = _group_install(config, group)
    if spec is None:
        return config.transformers_constraint
    return str(spec["transformers"])


def _exit_code_text(code: int) -> str:
    """An exit code as a person can look it up: Windows crash codes in hex."""
    if procutil.IS_WINDOWS and not 0 <= code <= 0xFFFF:
        return f"0x{code & 0xFFFFFFFF:08X}"
    return str(code)


def _is_native_crash(code: int) -> bool:
    """Killed by the OS rather than ended by Python (NTSTATUS error, POSIX signal)."""
    return code & 0xFFFFFFFF >= 0xC0000000 if procutil.IS_WINDOWS else code < 0


def _signed_exit_code(code: int) -> int:
    """``code`` in the range ``SystemExit`` passes on: 0xC0000005 would become -1."""
    return code - 0x1_0000_0000 if procutil.IS_WINDOWS and code > 0x7FFFFFFF else code


_DEVICE_PACKAGES = """
import importlib.metadata as m, re, sys
def pins(dist, marker):
    for line in m.requires(dist) or []:
        pin = re.match(r"([\\w.-]+)\\s*==\\s*([^\\s;]+)", line)
        if pin and re.search(marker, line):
            yield pin.groups()
def problem(chip):
    wanted = list(pins("torch", "extra == .device-" + chip + "\\\\b"))
    if not wanted:
        return "torch knows no " + chip
    for name, version in wanted:
        try:
            wanted += pins(name, "^rocm-sdk-device-")
            found = m.version(name)
        except m.PackageNotFoundError:
            return name + " missing"
        if found != version:
            return name + " " + found + " instead of " + version
    return ""
problems = [problem(chip) for chip in sys.argv[2:]]
bad = [p for p in problems if p]
print(bad[0] if bad and (sys.argv[1] == "all" or len(bad) == len(problems)) else "")
"""
"""argv: ``all`` or ``any``, then chips. Prints what is wrong with their kernel packages, without importing torch."""


def _device_packages_problem(config, det, py: str) -> str:
    """What is wrong with the kernel packages of the card in this venv; "" when complete.

    Without a card name (the adapter query failed, or a forced backend) one
    complete chip is enough: a failed query must not start a 3 GB download.
    """
    guessed = not det.gpu_name and not (config.rocm_windows or {}).get("device")
    proc = procutil.run([py, "-c", _DEVICE_PACKAGES, "any" if guessed else "all", *det.device_chips])
    return (proc.stdout or "").strip() if proc.returncode == 0 else "package metadata unreadable"


def _repair_torch(config, det, py: str, group: str) -> None:
    """Complete a torch install that is right by version but not by its files or kernels."""
    unfinished = not _is_done(_torch_marker(group))
    problem = "interrupted install" if unfinished else _device_packages_problem(config, det, py)
    if not problem:
        return
    ndjson.log(i18n.t("boot.torch_repair", problem=problem))
    _install_torch(config, det, py, group, 4, "deps", percent=10, reinstall=unfinished)


GPU_PROBE_TIMEOUT = 180.0
GPU_SEARCH_TIMEOUT = 30.0
GPU_SEARCH_DEVICES = 4
GPU_VISIBLE_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_GPU_PROBE_OK = "echokrautts-gpu-ok"
_GPU_NAMES = "echokrautts-gpu-names "
_NO_DEVICE = "(?!)"
_COMPUTE = f"assert (torch.ones(1, device='cuda') + 1).item() == 2.0; print('{_GPU_PROBE_OK}')"
_GPU_LIST = f"""
import json, re, sys, torch
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('{_GPU_NAMES}' + json.dumps(names), flush=True)
if not names:
    torch.cuda.get_device_name(0)
if len(names) == 1 and re.search(sys.argv[1], names[0], re.I):
    {_COMPUTE}
"""
"""argv: pattern of the names it may compute on. Lists every device; computes only on a single matching one."""
_GPU_CHECK = f"""
import sys, torch
name = torch.cuda.get_device_name(0)
assert sys.argv[1] in ('', name), 'expected ' + sys.argv[1] + ', got ' + name
{_COMPUTE}
"""
"""argv: name the visible device must have, or empty."""


def _run_probe(cmd: list[str], timeout: float, env: dict | None = None) -> tuple[int | None, str]:
    """Run ``cmd``; its exit code (None = timed out) and its combined output.

    Output goes to a file, not a pipe: a venv's ``python.exe`` on Windows is a
    launcher, and killing it alone leaves the real interpreter holding the pipe,
    on which ``subprocess.run`` would then wait forever.
    """
    with tempfile.TemporaryFile() as sink:
        proc = subprocess.Popen(  # noqa: S603
            cmd, stdout=sink, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
            **procutil.NO_WINDOW_KWARGS,
        )
        try:
            code: int | None = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
            if procutil.IS_WINDOWS:
                procutil.try_run(["taskkill", "/T", "/F", "/PID", str(proc.pid)])
            proc.kill()
            proc.wait()
        sink.seek(0)
        return code, sink.read().decode("utf-8", errors="replace")


def _device_names(output: str) -> list[str] | None:
    """The names ``_GPU_LIST`` printed, None when it did not get that far."""
    for line in output.splitlines():
        if line.startswith(_GPU_NAMES):
            return json.loads(line[len(_GPU_NAMES):])
    return None


def _pick_device(config, det, names: list[str]) -> int | None:
    """Index of the card the install was made for; None when no name fits."""
    def plain(name: str) -> str:
        return " ".join(name.split()).lower()

    settings = config.rocm_windows or {}
    pattern = settings.get("gpu_pattern") or _NO_DEVICE
    fits = [
        lambda name: bool(det.gpu_name) and plain(name) == plain(det.gpu_name),
        lambda name: gpu_detect.rocm_chip(config, name) in det.device_chips,
        lambda name: re.search(pattern, name, re.IGNORECASE) is not None,
    ]
    if settings.get("device"):
        # A chip set by hand decides between two cards; gpu_name is only the first adapter.
        fits[:2] = fits[1::-1]
    for fit in fits:
        for number, name in enumerate(names):
            if name and fit(name):
                return number
    return None


def _search_devices(py: str) -> list[str]:
    """The device names, each asked for in its own process ("" = that one crashed).

    For the case that merely listing all devices crashes on the integrated one.
    """
    names: list[str] = []
    for number in range(GPU_SEARCH_DEVICES):
        ndjson.progress(4, TOTAL_STEPS, "deps", i18n.t("step.gpu_search", number=number))
        env = {**os.environ, "HIP_VISIBLE_DEVICES": str(number)}
        _, output = _run_probe([py, "-c", _GPU_LIST, _NO_DEVICE], GPU_SEARCH_TIMEOUT, env)
        found = _device_names(output)
        if found == []:
            break
        names.append(found[0] if found else "")
    return names


def _record_device(det, hip_device: str | None) -> None:
    """Add the choice to ``detection.json``, for the test kit and for support."""
    cache = install_state.detection_path(STATE_DIR)
    if not cache.exists():
        return
    data = json.loads(cache.read_text(encoding="utf-8"))
    data.update(hip_device=hip_device, device_chips=det.device_chips)
    cache.write_text(json.dumps(data), encoding="utf-8")


def _try_gpu(config, det, py: str) -> tuple[int | None, str, str | None, str]:
    """Choose the graphics card, hide the others from every later process, compute on it once.

    ROCm 7.14 lists an integrated GPU next to the card, and computing on it kills
    the process. So no process computes while it sees more than one device.
    Returns exit code, output, a reason that is neither, and the visible device.
    """
    for var in GPU_VISIBLE_VARS:
        value = os.environ.get(var)
        if value:
            ndjson.log(i18n.t("boot.gpu_visible_by_user", var=var, value=value))
            return (*_run_probe([py, "-c", _GPU_CHECK, ""], GPU_PROBE_TIMEOUT), None, value)

    forced = (config.gpu_backend or "").strip().lower() == "rocm_win"
    supported = "" if forced else (config.rocm_windows or {}).get("gpu_pattern") or _NO_DEVICE
    code, output = _run_probe([py, "-c", _GPU_LIST, supported], GPU_PROBE_TIMEOUT)
    names = _device_names(output)
    if names is None and (code is None or _is_native_crash(code)):
        names = _search_devices(py)
        if _pick_device(config, det, names) is None:
            return code, output, None, ""
    elif not names or (len(names) == 1 and (code != 0 or _GPU_PROBE_OK in output)):
        return code, output, None, "0"

    chosen = _pick_device(config, det, names)
    if chosen is None:
        found = ", ".join(name for name in names if name)
        return code, output, i18n.t("boot.gpu_no_supported_device", names=found), ""
    os.environ["HIP_VISIBLE_DEVICES"] = str(chosen)
    ndjson.log(i18n.t("boot.gpu_selected", name=names[chosen], number=chosen))
    return (*_run_probe([py, "-c", _GPU_CHECK, names[chosen]], GPU_PROBE_TIMEOUT), None, str(chosen))


def _error_line(output: str) -> str:
    """The exception of a traceback; torch appends debugging hints below it."""
    lines = output.strip().splitlines()
    raised = [line for line in lines if re.match(r"[\w.]+(Error|Exception): ", line)]
    return (raised or lines or [""])[-1]


def _check_gpu(config, det, py: str, torch_version: str, group: str) -> bool:
    """Try the GPU in a throwaway process; True when the attempt was made.

    ROCm on Windows can die inside its own DLL (7.2.1 on the first HIP call with
    a display on the integrated graphics, 7.14 when computing on that GPU,
    ROCm/TheRock#9992). No ``except`` catches that, and f5-tts asks for the GPU
    at import, so it has to happen here before any engine is imported. A torch
    that is wrong or does not import is not this function's business: the
    foundation check rebuilds it.
    """
    if det.backend != "rocm_win" or _problem_of(_verify_torch, py, config, torch_version):
        return False
    _repair_torch(config, det, py, group)
    code, output, reason, visible = _try_gpu(config, det, py)
    works = reason is None and code == 0 and _GPU_PROBE_OK in output
    _record_device(det, visible if works else None)
    if works:
        return True

    spec = engines.spec_for(config.tts_backend)
    crashed = reason is None and code is not None and _is_native_crash(code)
    if reason is not None:
        error = reason
    elif code is None:
        error = f"no answer after {GPU_PROBE_TIMEOUT:.0f} s"
    elif crashed:
        error = f"exit code {_exit_code_text(code)}"
    else:
        error = _error_line(output) or f"exit code {_exit_code_text(code)}"
    if spec.gpu_backends:
        key = "boot.gpu_probe_crashed" if crashed else "boot.gpu_probe_failed"
        raise FatalError(i18n.t(key, name=spec.name, error=error))

    on_cpu_anyway = spec.id == "moss" and config.moss_device == "cpu"
    if on_cpu_anyway:
        ndjson.log(i18n.t("boot.gpu_probe_unused", name=spec.name, error=error))
    else:
        ndjson.log(i18n.t("boot.gpu_probe_cpu", name=spec.name, error=error), level="warning")
        if crashed:
            ndjson.log(i18n.t("boot.gpu_crash_hint"), level="warning")
    config.gpu_backend = "cpu"
    os.environ[torch_compat.HIDE_GPU_ENV] = "1"
    return True


def step_deps(config, det: gpu_detect.Detection) -> None:
    """Make sure the ACTIVE engine is installed and works — and nothing more.

    Per venv group a marker for the venv (foundation) and per engine one for the
    package. Every run re-verifies what the markers claim (a marker means an
    install finished, not that it still works): a broken foundation rebuilds the
    venv, a broken or missing engine is (re)installed in place.
    """
    index, step = 4, "deps"
    spec = engines.spec_for(config.tts_backend)
    reason = engines.install_refusal(spec, det.backend, config)
    if reason:
        raise FatalError(reason)
    group = engines.group_for(spec, det.backend)
    group_engines = [s.id for s in engines.engines_in(group, det.backend)]
    if group == engines.CPU_GROUP:
        # The whole step, verification included, is a plain CPU install: torch,
        # Python and index from config, never the GPU backend's wheels or its
        # torch_index_override.
        det = gpu_detect.cpu_detection()
    torch_version = det.torch_version or config.torch_version
    py = str(_venv_python(group))

    has_marker = _is_done(_deps_marker(group))
    # Without the marker the venv may still be there with a sound foundation —
    # typically a first install whose ENGINE step failed. Rebuilding it would
    # re-download torch and, on Windows, collide with whatever still holds
    # `.venv\Scripts` (live, 2026-11-12: the retry after a failed XTTS install
    # died with os error 5 after a minute of waiting). So: reuse it.
    probed = _venv_python(group).exists() and _check_gpu(config, det, py, torch_version, group)
    problem = (
        _foundation_problem(group, config, torch_version)
        if has_marker or _venv_python(group).exists()
        else "venv fehlt"
    )
    if problem is None:
        installed = [e for e in group_engines if _is_done(_engine_marker(e))]
        todo = [e for e in installed if _engine_problem(e, py, config)]
        if spec.id not in installed:
            todo.append(spec.id)
        if not todo and has_marker:
            ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.deps_present"), skipped=True)
            return
        if todo:
            names = ", ".join(engines.spec_for(e).name for e in todo)
            ndjson.log(i18n.t("boot.install_extend", names=names))
            _install_engines(config, det, py, todo, index, step, group=group)
        # Everything this venv claims to hold, not just what was added: a
        # new engine's resolution can move a package an older one needed.
        _verify_group(py, config, torch_version, sorted(set(installed) | set(todo)), group)
        _mark_done(_deps_marker(group))
        _mark_engines_installed(todo)
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.deps_extended"), done=True)
        return
    if has_marker:
        # The foundation itself is wrong (torch), which no amount of installing
        # fixes. Leaving the markers would hand the broken venv to the model step,
        # which then fails somewhere that explains nothing.
        ndjson.log(
            i18n.t("boot.install_rebuild", problem=problem),
            level="warning",
        )
        _clear_done(_deps_marker(group))
        for engine_id in group_engines:
            _clear_done(_engine_marker(engine_id))

    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.venv_create"))
    # A backend may bring its own interpreter: native-Windows ROCm runs on 3.12,
    # everything else on the configured 3.11. uv fetches a missing Python itself,
    # so this needs no extra step.
    python_version = det.python_version or config.python_version
    _clear_done(_torch_marker(group))
    _create_venv(python_version, index, step, target=_env_dir(group))
    _install_engines(config, det, py, [spec.id], index, step, group=group)
    if not probed:
        _check_gpu(config, det, py, torch_version, group)
    # Verify BEFORE marking done: an engine's resolution can leave a PyPI CPU
    # torch + torchcodec behind, which loads fine and crashes on the first
    # ``torchaudio.load``. Fail loudly so no marker caches a broken venv.
    _verify_group(py, config, torch_version, [spec.id], group)
    _mark_done(_deps_marker(group))
    _mark_engines_installed([spec.id])
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.deps_installed"), done=True)


def _mark_engines_installed(engine_ids: list[str]) -> None:
    """Set the engine markers — and drop their model markers.

    A (re)installed engine may be one whose weights were never downloaded: an
    install from before the engine existed carries a ``model.done`` that the
    legacy migration turned into "weights present" for it. Re-running its
    download is idempotent and costs a few HTTP checks for what is there; not
    re-running it once started a server with no model ("Repo id must use
    alphanumeric chars … models\\moss_tts_nano").
    """
    for engine_id in engine_ids:
        _mark_done(_engine_marker(engine_id))
        _clear_model_markers(engines.spec_for(engine_id))


def _install_moss(config, py: str, index: int, step: str) -> None:
    """Install the MOSS-TTS-Nano engine from a pinned source archive.

    Three deliberate choices, each of which would otherwise bite:

    * **A GitHub archive URL, not ``git+https://``.** MOSS publishes no PyPI
      package, and the git form would need git installed on the user's machine —
      which a one-click installer cannot assume on Windows.
    * **A COMMIT, not a branch.** A moving ``main`` would change what users get
      without a single line changing in this repo.
    * **``--no-deps``.** MOSS declares ``torch==2.7.0``; installed with deps, pip
      would fetch that from PyPI and replace the CUDA/ROCm build with a CPU one.
      The re-pin that follows in :func:`step_deps` owns torch. Its other
      dependencies are already in this venv, so only the genuinely missing ones
      are listed in ``config.moss_install["deps"]``.

    ``WeTextProcessing`` from MOSS's requirements.txt is deliberately NOT
    installed: it needs ``pynini``, which has no Windows wheels, and it is
    optional — the import is lazy and there are only zh/en normalizers anyway.
    """
    spec = config.moss_install or {}
    package = spec.get("package")
    if not package:  # explicitly disabled by config → engine simply unavailable
        return
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.installing", name="MOSS-TTS-Nano"), percent=65)
    _run_uv(["pip", "install", "--python", py, "--no-deps", str(package)], index, step)
    deps = [str(d) for d in (spec.get("deps") or [])]
    if deps:
        _run_uv(["pip", "install", "--python", py, *deps], index, step)
    # onnxruntime is MOSS's faster runtime (same weights, ~2.5x on the CPU) and
    # is installed here rather than as a MOSS dep, because MOSS is installed
    # --no-deps and its own requirements never reach the venv.
    onnx_deps = [str(d) for d in ((config.moss_onnx_install or {}).get("deps") or [])]
    if onnx_deps:
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.installing", name="ONNX Runtime"), percent=70)
        _run_uv(["pip", "install", "--python", py, *onnx_deps], index, step)


def _verify_moss(py: str, config) -> None:
    """Assert the MOSS runtime imports — before any marker is written.

    Because the install is ``--no-deps``, a missing package does not fail the
    install; it fails the first time somebody selects the backend, long after the
    install "worked". The import checked here is the top-level module the worker
    actually loads, not the package name — MOSS ships its runtime as a top-level
    module rather than inside its package, so importing the package alone would
    prove nothing.
    """
    if not (config.moss_install or {}).get("package"):
        return
    _verify_import(
        py, "MOSS-TTS-Nano", _compat_statement("from moss_tts_nano_runtime import NanoTTSService"),
        hint="Check config.moss_install (it installs --no-deps on purpose).",
    )


def _verify_moss_onnx(py: str, config) -> None:
    """Assert MOSS's ONNX runtime is installed — the FASTER of its two runtimes.

    Missing, the engine still works: it falls back to PyTorch and says so. That
    is the right behaviour at request time and the wrong thing to rely on at
    install time, because the fallback is roughly 2.5x slower and silent to
    anyone not reading the log.

    This is what makes an UPGRADE repair itself. An install from before ONNX
    existed has a valid `deps.done`, so without a probe that notices the missing
    package the whole dependency step is skipped and the package never arrives —
    the same shape of bug as the 0.0.1.0 upgrade, where an older marker skipped
    the step that would have installed a newly added engine. Reported as
    REPAIRABLE: the venv is fine, it is one small package short.

    Both imports matter: the wheel alone is not enough, the vendor's ONNX module
    has to load too.
    """
    if not ((config.moss_onnx_install or {}).get("deps")):
        return  # switched off by config → the engine simply uses PyTorch
    proc = procutil.run([py, "-c", _compat_statement("import onnxruntime, onnx_tts_runtime")])
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise FatalError(
            "moss onnx runtime missing: " + " | ".join(tail) + ". "
            "It is reinstalled on the next start."
        )


def _verify_foundation(py: str, config, torch_version: str, group: str = engines.CLASSIC_GROUP) -> None:
    """The group-wide assertions: pinned torch without torchcodec, and the
    group's transformers — classic: still below 5 (XTTS's ``isin_mps_friendly``
    is the canary); qwen and omnivoice: exactly their pinned 5.x."""
    _verify_torch(py, config, expected_version=torch_version)
    if _group_install(config, group) is not None:
        _verify_transformers_version(py, _group_transformers(config, group))
    else:
        _verify_transformers(py)


def _verify_transformers_version(py: str, requirement: str) -> None:
    """Assert an exact ``transformers==X`` pin held (other forms are not checked)."""
    if "==" not in requirement:
        return
    expected = requirement.split("==", 1)[1].strip()
    proc = procutil.run([py, "-c", "import transformers; print(transformers.__version__)"])
    found = (proc.stdout or "").strip().splitlines()[-1:] if proc.returncode == 0 else []
    if found != [expected]:
        raise FatalError(
            f"transformers verification failed: expected {expected}, found "
            f"{found[0] if found else (proc.stderr or '').strip()[-200:]}. The venv is rebuilt."
        )


def _verify_group(
    py: str, config, torch_version: str, engine_ids: list[str], group: str = engines.CLASSIC_GROUP
) -> None:
    """Every install assertion for a venv and the engines it holds — raises.

    Runs before any marker is written, so a bad resolve is never cached.
    """
    _verify_foundation(py, config, torch_version, group)
    for engine_id in engine_ids:
        ENGINE_VERIFIERS[engine_id](py, config)


def _compat_statement(statement: str, coqui: bool = False) -> str:
    """Prefix a probe with ``torch_compat``, loaded from THIS wrapper's ``src``.

    The probe runs in the venv with no cwd, so ``src`` would otherwise resolve to
    the copy installed in the venv, which an older install may lack. A failing
    probe would turn into a needless rebuild of a working CUDA venv.
    """
    steps = "torch_compat.prepare(); " + ("torch_compat.import_coqui(); " if coqui else "")
    return (
        f"import sys; sys.path.insert(0, {str(WRAPPER_ROOT)!r}); "
        f"from src import torch_compat; {steps}{statement}"
    )


def _verify_import(py: str, label: str, statement: str, hint: str = "") -> None:
    """Assert ``statement`` runs in the venv; the failure carries the real error.

    A reinstall does not cure an import that fails after a clean install (it
    reinstalls the same packages), so the text asks for the log instead.
    """
    proc = procutil.run([py, "-c", statement])
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        error = " | ".join(tail) + "." + (f" {hint}" if hint else "")
        raise FatalError(i18n.t("boot.engine_unloadable", name=label, error=error))


def _verify_xtts(py: str, config) -> None:
    """Assert coqui's XTTS model code imports (what the worker loads first)."""
    _verify_import(py, "XTTS", _compat_statement("from TTS.tts.models.xtts import Xtts", coqui=True))


def _verify_qwen(py: str, config) -> None:
    """Assert faster-qwen3-tts imports (it pulls qwen-tts-hf + transformers 5)."""
    _verify_import(py, "Qwen", "from faster_qwen3_tts import FasterQwen3TTS")


def _verify_omnivoice(py: str, config) -> None:
    """Assert omnivoice imports the way the worker loads it (hub kernels off)."""
    _verify_import(
        py, "OmniVoice",
        'import os; os.environ["USE_HUB_KERNELS"]="0"; from omnivoice import OmniVoice',
    )


def _verify_pocket(py: str, config) -> None:
    """Assert Kyutai's pocket-tts imports (CPU engine)."""
    _verify_import(py, "Pocket TTS", "from pocket_tts import TTSModel")


def _verify_moss_all(py: str, config) -> None:
    _verify_moss(py, config)
    _verify_moss_onnx(py, config)


def _verify_f5(py: str, config=None) -> None:
    """Assert the F5 engine imports — the resolution has more ways to rot than torch.

    Reported live: an old ``datasets`` (pre-2.16) subclasses
    ``pyarrow.PyExtensionType``, which pyarrow removed, so the install succeeds
    and the FIRST use dies with "module 'pyarrow' has no attribute
    'PyExtensionType'" from a traceback whose frames name neither the wrapper
    nor the pinned package. ``config.datasets_constraint`` prevents that
    particular resolution; this import catches whatever the next one is,
    including in a venv that predates the constraint.
    """
    _verify_import(py, "F5-TTS", _compat_statement("import f5_tts.api"))


def _verify_torch(py: str, config, expected_version: str | None = None) -> None:
    """Assert the venv ended up with the pinned, torchcodec-free torch.

    ``expected_version`` lets a backend override the configured pin. With a local
    part (``2.12.0+rocm7.14.0``) the whole version has to match: PyPI has a CPU
    build of the same base version. torchcodec must
    still be absent either way: ``audio_compat`` keeps ``torchaudio.load``
    decoding through soundfile, so torchcodec would only re-introduce the FFmpeg
    dependency the wrapper avoids.
    """
    expected = expected_version or config.torch_version
    code = (
        "import json, importlib.util as u, torch;"
        "print(json.dumps({'v': torch.__version__,"
        " 'codec': u.find_spec('torchcodec') is not None}))"
    )
    proc = procutil.run([py, "-c", code])
    if proc.returncode != 0:
        raise FatalError(f"torch verification failed to run: {proc.stderr.strip()}")
    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise FatalError(f"torch verification: unparseable output {proc.stdout!r}") from exc
    found = str(info.get("v", ""))
    if "+" not in expected:
        found = found.split("+")[0]
    if found != expected or info.get("codec"):
        raise FatalError(
            f"torch verification failed: installed={info!r}; "
            f"expected torch=={expected} and no torchcodec. "
            "The project install re-introduced an incompatible torch/torchcodec; "
            "the installation is rebuilt."
        )


def _verify_transformers(py: str) -> None:
    """Assert transformers still provides the symbol XTTS needs.

    coqui-tts imports ``transformers.pytorch_utils.isin_mps_friendly``, removed in
    transformers 5.x. If the resolve slipped a 5.x past the pin, XTTS would import
    fine but crash at model-load — so fail HERE (before any marker) so the next run
    rebuilds instead of freezing a venv that only breaks when you pick the XTTS
    backend (SPEC §3 idempotency must not cache a half-broken venv)."""
    proc = procutil.run([py, "-c", "from transformers.pytorch_utils import isin_mps_friendly"])
    if proc.returncode != 0:
        raise FatalError(
            "transformers verification failed: XTTS requires "
            "transformers.pytorch_utils.isin_mps_friendly (removed in transformers "
            "5.x). Constrain transformers<5 (config.transformers_constraint); "
            "the installation is rebuilt."
        )


# Per engine: how it is installed into its group's venv, and how that install
# is proven to work. Keys must be exactly ``engines.KNOWN_BACKENDS`` (a test
# holds them to it).
ENGINE_INSTALLERS = {
    "f5": _install_f5, "xtts": _install_xtts, "moss": _install_moss,
    "pocket": _install_pocket,
    "qwen-0.6b": _install_qwen, "qwen-1.7b": _install_qwen,
    "omnivoice": _install_omnivoice,
}
ENGINE_VERIFIERS = {
    "f5": _verify_f5, "xtts": _verify_xtts, "moss": _verify_moss_all,
    "pocket": _verify_pocket,
    "qwen-0.6b": _verify_qwen, "qwen-1.7b": _verify_qwen,
    "omnivoice": _verify_omnivoice,
}


def _popen_forward(cmd: list[str], env: dict, on_line: Callable[[str], None] | None = None) -> int:
    """Run a venv command, forwarding its stdout line-by-line to ours.

    Used for long child runs (model download, server) so their NDJSON reaches
    the host live and the pipe is continuously drained (SPEC §13.1). stderr is
    inherited so tracebacks flow straight through.
    """
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        cwd=str(WRAPPER_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        encoding="utf-8",
        bufsize=1,
        **procutil.NO_WINDOW_KWARGS,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if on_line is not None:
                on_line(line)
    except KeyboardInterrupt:
        # The child is detached (CREATE_NO_WINDOW) and won't receive the console
        # Ctrl+C, so terminate it explicitly instead of leaving it orphaned.
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    return proc.wait()


def step_model(config, backend: str = "") -> None:
    """Download the weights of the ACTIVE engine (F5: of the active language).

    The engine is chosen at start, and a switch is a restart that downloads the
    next one (lazy install, 2026-11-12) — the install-everything era cost
    ~12 GB of weights per installation, whatever engine was used.
    """
    index, step = 5, "model"
    spec = engines.spec_for(config.tts_backend)
    marker = _model_marker(spec, config.language, config)
    if _is_done(marker):
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.models_present"), skipped=True)
        return
    py = str(_venv_python(engines.group_for(spec, backend)))
    env = _backend_env(_server_env(config), backend)
    # Let the download sub-processes emit their per-file progress bars onto THIS
    # same "Step 5/6 · model" bar (src.progress.ModelProgress reads these).
    env["F5W_STEP_INDEX"] = str(index)
    env["F5W_STEP_TOTAL"] = str(TOTAL_STEPS)
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.model_loading", name=spec.name), percent=0)
    cmd = [py, "-m", spec.model_module]
    if spec.per_language:
        cmd.append("--active-language")
    code = _popen_forward(cmd, env)
    if code != 0:
        raise FatalError(i18n.t("boot.model_failed", name=spec.name, code=_exit_code_text(code)))
    # NOT fatal (MOSS's ONNX graphs): the engine falls back to its slower
    # runtime and says so, and a failed optional download must not cost a user
    # an otherwise working install.
    for module in spec.optional_model_modules:
        ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.extra_model", module=module), percent=80)
        if _popen_forward([py, "-m", module], env) != 0:
            ndjson.log(
                i18n.t("boot.extra_model_failed", module=module, name=spec.name),
                level="warning",
            )
    # NO voice pack here, on purpose (2026-09-10). The voices belong to the
    # Echokraut plugin, which installs them itself — a native install is always
    # driven by that plugin, so fetching them here would be a second party
    # writing into the same folder. `src/voicepack.py` stays for the CONTAINER,
    # where there is no plugin and an empty samples volume means every /tts is
    # a 404; `docker/entrypoint.sh` calls it.
    _mark_done(marker)
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.models_loaded"), percent=100, done=True)


def _env_value(value) -> str:
    """Serialize one resolved config value into its ``F5W_*`` string form.

    The inverse of ``config._coerce``: bools as true/false, lists comma-joined,
    dicts as JSON, ``None`` as the empty string (which _coerce maps back to None
    for the nullable fields).
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def _config_env(config) -> dict:
    """Every resolved config field as an ``F5W_*`` variable.

    The server runs as a *subprocess* that re-runs ``load_config`` from scratch,
    so anything the host passed to bootstrap.py on the command line is invisible
    to it unless forwarded. This used to be a hand-written list of a few fields,
    which silently dropped every other flag: ``--xtts-fp16 true`` reached the
    bootstrap but not the server, which then read ``xtts_fp16: false`` from
    config.json and ran without fp16 while ``/health`` honestly reported it off.
    Forwarding the whole resolved config removes the class of bug — the server
    can no longer disagree with the config the bootstrap resolved.
    """
    from dataclasses import fields as _fields

    from src.config import ENV_PREFIX

    return {
        ENV_PREFIX + f.name.upper(): _env_value(getattr(config, f.name))
        for f in _fields(config)
    }


def _server_env(config) -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(WRAPPER_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    config.models_path.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(config.models_path)
    env["HF_HUB_CACHE"] = str(config.models_path)
    if config.hf_endpoint:
        env["HF_ENDPOINT"] = config.hf_endpoint
    # Propagate the resolved config so the server subprocess honors every flag
    # the host passed to bootstrap.py, not just config.json defaults.
    env.update(_config_env(config))
    # The server watches this pid and self-exits when it dies, so it can never be
    # orphaned (closed console window, killed bootstrap, etc.). An explicit
    # --parent-pid (e.g. the C# host) wins; otherwise watch bootstrap itself.
    # Set AFTER the bulk forwarding, which would otherwise write a bare "".
    env["F5W_PARENT_PID"] = str(config.parent_pid or os.getpid())
    # The server sees a parent pid either way, so "started by the local plugin"
    # (an explicit --parent-pid) is decided here for the auto stale days.
    if config_mod.response_cache_stale_days_setting(config.response_cache_stale_days) is None:
        env["F5W_RESPONSE_CACHE_STALE_DAYS"] = str(response_cache.stale_days(config))
    # Both engines are installed; the XTTS env is harmless for the F5 backend.
    # Accept the CPML non-interactively and keep XTTS weights under models/.
    env["COQUI_TOS_AGREED"] = "1"
    env["TTS_HOME"] = str(config.models_path)
    spec = engines.ENGINES.get(config.tts_backend)
    if spec is not None:
        env.update(spec.runtime_env)
    return env


def _backend_env(env: dict, backend: str) -> dict:
    """Add what a detection backend needs in the engine processes' environment.

    rocm_win: flash/mem-efficient attention, which torch calls experimental on
    RDNA and otherwise replaces by the math path (F5 rtf 4 -> 0.3, tester run
    2026-12-06). A value already set (``=0``) wins.
    """
    if backend == "rocm_win":
        env.setdefault(gpu_detect.ROCM_AOTRITON_ENV, "1")
    return env


class _StartOutcome:
    """Whether the server's events already told the host how the start went."""

    def __init__(self) -> None:
        self.reported = False

    def __call__(self, line: str) -> None:
        if self.reported:
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        if isinstance(event, dict):
            self.reported = event.get("event") == "ready" or (
                event.get("event") == "error" and event.get("fatal") is True
            )


# The plugin may read a finished answer minutes later; uvicorn's default of 5 s
# closes the connection first and Windows then drops the unread audio.
KEEP_ALIVE_SECONDS = 600


def step_serve(config, backend: str = "") -> int:
    index, step = 6, "serve"
    ndjson.progress(index, TOTAL_STEPS, step, i18n.t("step.server_start", host=config.host, port=config.port))
    env = _backend_env(_server_env(config), backend)
    # A native crash (driver, CUDA/HIP DLL) otherwise leaves no trace on stderr.
    env.setdefault("PYTHONFAULTHANDLER", "1")
    cmd = [
        str(_venv_python(engines.group_for(engines.spec_for(config.tts_backend), backend))), "-m", "uvicorn",
        "src.server:create_app", "--factory",
        "--host", config.host, "--port", str(config.port),
        "--log-level", "warning",
        "--timeout-keep-alive", str(KEEP_ALIVE_SECONDS),
    ]
    # Forward the server's stdout line-by-line (NOT a bare inherited fd: a child
    # writing to an inherited, block-buffered pipe swallowed the ``ready`` event
    # the host blocks on). Keeps bootstrap.py as the stable parent the host's
    # Process handle tracks.
    outcome = _StartOutcome()
    code = _popen_forward(cmd, env, on_line=outcome)
    if code != 0 and not outcome.reported:
        ndjson.error(i18n.t("boot.server_died", code=_exit_code_text(code)), fatal=True)
    return _signed_exit_code(code)


def verify_installed(config) -> None:
    """Re-run the install verification of the active engine's venv; raises.

    The last build step of a Docker image, where the venv was copied from the
    builder stage: installs nothing, takes no lock and writes nothing (no
    ``.state``, no detection cache), so the image carries none of it.
    """
    det = gpu_detect.detect_backend(config)
    spec = engines.spec_for(config.tts_backend)
    group = engines.group_for(spec, det.backend)
    if group == engines.CPU_GROUP:
        det = gpu_detect.cpu_detection()
    py = _venv_python(group)
    if not py.exists():
        raise FatalError(f"verify-only: no venv for {spec.name} at {py.parent.parent}")
    _verify_group(str(py), config, det.torch_version or config.torch_version, [spec.id], group)
    ndjson.log(f"verify-only: {spec.name} in {py.parent.parent} verified on {det.backend}")


# ---------------------------------------------------------------------- main
INSTALL_ONLY = "--install-only"
"""Install and verify the active engine, then exit: no model download, no server."""
VERIFY_ONLY = "--verify-only"
"""Verify the installed venv of the active engine (``verify_installed``), then exit."""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    install_only = INSTALL_ONLY in args
    verify_only = VERIFY_ONLY in args
    args = [a for a in args if a not in (INSTALL_ONLY, VERIFY_ONLY)]
    ndjson.starting()
    # Only this run's own GPU check may hide the GPU from its children.
    os.environ.pop(torch_compat.HIDE_GPU_ENV, None)
    # Guarantee no orphaned server/VRAM if we die for any reason (SPEC §13.2).
    _install_kill_on_close_job()
    try:
        if install_only and verify_only:
            raise FatalError(f"{INSTALL_ONLY} and {VERIFY_ONLY} exclude each other")
        config = load_config(args)
        if verify_only:
            verify_installed(config)
            return 0
        _claim_install_folder()
        _purge_trash(config)
        step_uv()
        step_python(config.python_version)
        det = step_detect(config)
        _migrate_legacy_markers(config)
        step_deps(config, det)
        if install_only:
            ndjson.log(f"install-only: {config.tts_backend} installed on {det.backend}, model and server skipped")
            return 0
        step_model(config, det.backend)
        return step_serve(config, det.backend)
    except FatalError as exc:
        ndjson.error(exc.message, fatal=True)
        return 1
    except KeyboardInterrupt:
        ndjson.shutdown()
        return 0
    except Exception as exc:  # noqa: BLE001 — top-level guard (SPEC §13.2)
        import traceback

        traceback.print_exc(file=sys.stderr)
        ndjson.error(i18n.t("boot.unexpected", error=exc), fatal=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
