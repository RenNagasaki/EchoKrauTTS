"""The GPU check on rocm_win: a HIP runtime that kills its process must not take
the installation with it (ROCm 7.2.1 with a display on the integrated graphics)."""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
import time
from pathlib import Path

import pytest

from src import i18n, torch_compat
from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
HIDE = "ECHOKRAUTTS_HIDE_GPU"
CRASH = 0xC0000005
OK = (0, "echokrautts-gpu-ok AMD Radeon RX 9070 XT\n")


class _Proc:
    def __init__(self, stdout="", returncode=0):
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


@pytest.fixture
def bootstrap(monkeypatch, tmp_path):
    """step_deps on fakes; ``mod.events`` is the order of installs, probes and checks."""
    spec = importlib.util.spec_from_file_location(
        "bootstrap_gpu_probe_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.events, mod.logs = [], []
    mod.torch_version = "2.9.1"
    # Set, then deleted: monkeypatch restores the variable step_deps may set.
    monkeypatch.setenv(HIDE, "x")
    monkeypatch.delenv(HIDE)
    monkeypatch.setattr(mod, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(mod, "VENV_DIR", tmp_path / ".venv")
    monkeypatch.setattr(mod, "WRAPPER_ROOT", tmp_path)
    monkeypatch.setattr(mod, "_platform_key", lambda: "win")
    monkeypatch.setattr(mod.procutil, "IS_WINDOWS", True)
    monkeypatch.setattr(mod, "_run_uv", lambda args, *_: mod.events.append(args[0]))
    monkeypatch.setattr(mod, "_verify_group", lambda *a, **k: mod.events.append("verify"))
    monkeypatch.setattr(mod, "_foundation_problem", lambda *a: None)
    monkeypatch.setattr(mod, "_engine_problem", lambda *a: mod.events.append("engine-check"))
    monkeypatch.setattr(
        mod.procutil, "run",
        lambda *a, **k: _Proc(json.dumps({"v": mod.torch_version, "codec": False})),
    )
    monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
    monkeypatch.setattr(
        mod.ndjson, "log", lambda message, level="info": mod.logs.append((getattr(message, "key", None), level))
    )
    return mod


def _probe_gives(bootstrap, monkeypatch, result):
    monkeypatch.setattr(bootstrap, "_run_probe", lambda *a: bootstrap.events.append("probe") or result)


def _detection(bootstrap, backend="rocm_win"):
    return bootstrap.gpu_detect.Detection(
        backend=backend, device="cuda", torch_index_url="https://example.invalid/x",
        torch_version="2.9.1", python_version="3.12",
    )


def _existing_venv(bootstrap, group, *markers):
    python = bootstrap._venv_python(group)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    for name in markers:
        bootstrap._mark_done(name)


def _markers(bootstrap):
    return sorted(p.name for p in bootstrap.STATE_DIR.glob("*")) if bootstrap.STATE_DIR.exists() else []


@pytest.mark.parametrize("engine", ["omnivoice", "qwen-0.6b"])
def test_a_crash_stops_a_gpu_engine_before_it_is_checked(bootstrap, monkeypatch, engine):
    _probe_gives(bootstrap, monkeypatch, (CRASH, "Windows fatal exception: access violation"))
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_deps(Config(tts_backend=engine), _detection(bootstrap))
    assert err.value.message.key == "boot.gpu_probe_crashed"
    assert "0xC0000005" in err.value.message
    assert bootstrap.events[-1] == "probe"
    assert "verify" not in bootstrap.events
    assert _markers(bootstrap) == []


def test_an_installed_gpu_engine_is_stopped_before_its_import_check(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "omnivoice", "deps-omnivoice", "engine-omnivoice")
    _probe_gives(bootstrap, monkeypatch, (CRASH, ""))
    with pytest.raises(bootstrap.FatalError):
        bootstrap.step_deps(Config(tts_backend="omnivoice"), _detection(bootstrap))
    assert bootstrap.events == ["probe"]


@pytest.mark.parametrize("engine", ["f5", "xtts"])
def test_a_crash_moves_other_engines_to_the_cpu_for_good(bootstrap, monkeypatch, engine):
    _probe_gives(bootstrap, monkeypatch, (CRASH, ""))
    config = Config(tts_backend=engine)

    bootstrap.step_deps(config, _detection(bootstrap))

    env = bootstrap._server_env(config)
    assert env["F5W_GPU_BACKEND"] == "cpu"
    assert env[HIDE] == "1"
    assert bootstrap.logs == [("boot.gpu_probe_cpu", "warning"), ("boot.gpu_crash_hint", "warning")]
    assert bootstrap.events[-2:] == ["probe", "verify"]

    started = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env, **_k: started.append(cmd) or 0)
    bootstrap.step_serve(config, "rocm_win")
    assert Path(started[0][0]) == bootstrap._venv_python("classic")


def test_moss_on_its_default_cpu_gets_no_advice_to_switch_to_moss(bootstrap, monkeypatch):
    _probe_gives(bootstrap, monkeypatch, (CRASH, ""))
    bootstrap.step_deps(Config(tts_backend="moss"), _detection(bootstrap))
    assert bootstrap.logs == [("boot.gpu_probe_unused", "info")]
    assert bootstrap.os.environ[HIDE] == "1"


def test_moss_set_to_the_gpu_is_warned_about_the_cpu(bootstrap, monkeypatch):
    _probe_gives(bootstrap, monkeypatch, (CRASH, ""))
    bootstrap.step_deps(Config(tts_backend="moss", moss_device="cuda"), _detection(bootstrap))
    assert bootstrap.logs == [("boot.gpu_probe_cpu", "warning"), ("boot.gpu_crash_hint", "warning")]


def test_the_moss_checks_hide_the_gpu_before_they_import_moss(bootstrap, monkeypatch):
    statements = []
    monkeypatch.setattr(bootstrap.procutil, "run", lambda cmd, **_k: statements.append(cmd[-1]) or _Proc())
    bootstrap._verify_moss_all("py", Config())
    assert len(statements) == 2
    for statement, module in zip(statements, ("moss_tts_nano_runtime", "onnx_tts_runtime")):
        assert 0 <= statement.index("torch_compat.prepare()") < statement.index(module)


@pytest.mark.parametrize("module", ["src.moss_backend", "src.moss_onnx_backend"])
def test_the_moss_downloads_hide_the_gpu_first(monkeypatch, capsys, module):
    def prepare():
        raise RuntimeError("prepare came first")

    monkeypatch.setattr(torch_compat, "prepare", prepare)
    monkeypatch.setattr(sys, "argv", [module])
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module(module, run_name="__main__")
    assert stop.value.code == 1
    assert "prepare came first" in capsys.readouterr().out


@pytest.mark.parametrize("result, part", [
    ((None, ""), "no answer after 180 s"),
    ((1, "Traceback\nRuntimeError: No HIP GPUs are available\n"), "No HIP GPUs are available"),
])
def test_other_failures_name_the_error_and_not_the_monitor(bootstrap, monkeypatch, result, part):
    before = i18n.active()
    i18n.set_language("en")
    try:
        _probe_gives(bootstrap, monkeypatch, result)
        with pytest.raises(bootstrap.FatalError) as err:
            bootstrap.step_deps(Config(tts_backend="omnivoice"), _detection(bootstrap))
    finally:
        i18n.set_language(before)
    assert err.value.message.key == "boot.gpu_probe_failed"
    assert part in err.value.message
    assert "monitor" not in err.value.message


def test_a_working_gpu_changes_nothing(bootstrap, monkeypatch):
    _probe_gives(bootstrap, monkeypatch, OK)
    config = Config(tts_backend="xtts")
    bootstrap.step_deps(config, _detection(bootstrap))
    assert config.gpu_backend == "auto"
    assert HIDE not in bootstrap.os.environ
    assert bootstrap.events.count("probe") == 1
    assert _markers(bootstrap) == ["deps-classic.done", "engine-xtts.done"]


def test_an_existing_venv_is_probed_once_and_before_its_engines(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "classic", "deps-classic", "engine-f5")
    _probe_gives(bootstrap, monkeypatch, OK)
    bootstrap.step_deps(Config(tts_backend="xtts"), _detection(bootstrap))
    assert bootstrap.events[:2] == ["probe", "engine-check"]
    assert bootstrap.events.count("probe") == 1


def test_a_wrong_torch_is_rebuilt_and_only_then_probed(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "classic", "deps-classic", "engine-xtts")
    bootstrap.torch_version = "2.12.1"
    monkeypatch.setattr(bootstrap, "_foundation_problem", lambda *a: "torch verification failed")

    def run_uv(args, *_):
        bootstrap.events.append(args[0])
        bootstrap.torch_version = "2.9.1"

    monkeypatch.setattr(bootstrap, "_run_uv", run_uv)
    _probe_gives(bootstrap, monkeypatch, OK)
    bootstrap.step_deps(Config(tts_backend="xtts"), _detection(bootstrap))
    assert bootstrap.events[0] == "venv"
    assert bootstrap.events[-2:] == ["probe", "verify"]


@pytest.mark.parametrize("engine, backend", [("xtts", "cuda"), ("xtts", "rocm"), ("pocket", "rocm_win")])
def test_no_probe_where_no_rocm_win_engine_runs(bootstrap, monkeypatch, engine, backend):
    _probe_gives(bootstrap, monkeypatch, (CRASH, ""))
    bootstrap.step_deps(Config(tts_backend=engine, language="de"), _detection(bootstrap, backend))
    assert "probe" not in bootstrap.events


def test_an_inherited_hide_variable_does_not_survive_the_start(bootstrap, monkeypatch):
    monkeypatch.setenv(HIDE, "1")
    seen = []

    def stop(_args):
        seen.append(bootstrap.os.environ.get(HIDE))
        raise bootstrap.FatalError("stop here")

    monkeypatch.setattr(bootstrap, "_install_kill_on_close_job", lambda: None)
    monkeypatch.setattr(bootstrap, "load_config", stop)
    assert bootstrap.main([]) == 1
    assert seen == [None]


def test_run_probe_reports_exit_code_and_output(bootstrap, monkeypatch):
    monkeypatch.setattr(bootstrap.procutil, "IS_WINDOWS", sys.platform == "win32")
    code, output = bootstrap._run_probe(
        [sys.executable, "-c", "import sys; print('out'); sys.stderr.write('err'); sys.exit(7)"], 60.0
    )
    assert code == 7
    assert "out" in output and "err" in output


def test_run_probe_returns_although_a_grandchild_keeps_the_output_open(bootstrap, monkeypatch):
    monkeypatch.setattr(bootstrap.procutil, "IS_WINDOWS", sys.platform == "win32")
    launcher = (
        "import subprocess, sys, time;"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)']); time.sleep(20)"
    )
    start = time.monotonic()
    code, _ = bootstrap._run_probe([sys.executable, "-c", launcher], 1.0)
    assert code is None
    assert time.monotonic() - start < 15
