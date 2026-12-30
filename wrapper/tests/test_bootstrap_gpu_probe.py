"""The GPU check on rocm_win: a HIP runtime that kills its process must not take
the installation with it, and nothing may compute on an integrated GPU
(ROCm/TheRock#9992)."""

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
CARD = "AMD Radeon RX 9070 XT"
IGPU = "AMD Radeon(TM) Graphics"
TORCH = "2.12.0+rocm7.14.0"


def _names(*names):
    return "echokrautts-gpu-names " + json.dumps(list(names)) + "\n"


# Computing on an integrated GPU, ROCm 7.14.0 on Windows, 2026-12-30.
HIP_ERROR = """Traceback (most recent call last):
  File "<string>", line 8, in <module>
torch.AcceleratorError: CUDA error: device kernel image is invalid
Search for `hipErrorInvalidImage' in https://rocm.docs.amd.com/projects/HIP/en/latest/index.html for more information.
For debugging consider passing AMD_SERIALIZE_KERNEL=3
Device-side assertion tracking was not enabled by user.
"""


OK = (0, _names(CARD) + "echokrautts-gpu-ok\n")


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
    mod.torch_version = TORCH
    # Set, then deleted: monkeypatch restores the variable step_deps may set.
    monkeypatch.setenv(HIDE, "x")
    monkeypatch.delenv(HIDE)
    for var in mod.GPU_VISIBLE_VARS:
        monkeypatch.setenv(var, "x")
        monkeypatch.delenv(var)
    monkeypatch.setattr(mod, "_device_packages_problem", lambda *a: "")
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
        torch_version=TORCH, python_version="3.12",
        torch_packages=[f"torch[device-gfx1201]=={TORCH}"] if backend == "rocm_win" else [],
        device_chips=["gfx1201"], gpu_name=CARD,
    )


def _existing_venv(bootstrap, group, *markers):
    python = bootstrap._venv_python(group)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    for name in (*markers, f"torch-{group}"):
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
    assert _markers(bootstrap) == [f"torch-{'qwen' if engine.startswith('qwen') else engine}.done"]


def test_an_installed_gpu_engine_is_stopped_before_its_import_check(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "omnivoice", "deps-omnivoice", "engine-omnivoice")
    _probe_gives(bootstrap, monkeypatch, (CRASH, _names(CARD)))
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
    ((1, _names(IGPU) + HIP_ERROR), "(ROCm): torch.AcceleratorError: CUDA error: device kernel image is invalid."),
    ((1, "the runtime gave up\n"), "(ROCm): the runtime gave up."),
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
    assert _markers(bootstrap) == ["deps-classic.done", "engine-xtts.done", "torch-classic.done"]
    assert "HIP_VISIBLE_DEVICES" not in bootstrap.os.environ


def test_an_existing_venv_is_probed_once_and_before_its_engines(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "classic", "deps-classic", "engine-f5")
    _probe_gives(bootstrap, monkeypatch, OK)
    bootstrap.step_deps(Config(tts_backend="xtts"), _detection(bootstrap))
    assert bootstrap.events[:2] == ["probe", "engine-check"]
    assert bootstrap.events.count("probe") == 1


def test_a_wrong_torch_is_rebuilt_and_only_then_probed(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "classic", "deps-classic", "engine-xtts")
    bootstrap.torch_version = "2.9.1+rocm7.2.1"
    monkeypatch.setattr(bootstrap, "_foundation_problem", lambda *a: "torch verification failed")

    def run_uv(args, *_):
        bootstrap.events.append(args[0])
        bootstrap.torch_version = TORCH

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
    assert [var for var in bootstrap.GPU_VISIBLE_VARS if var in bootstrap.os.environ] == []


# ------------------------------------------------------- choosing the device
class _Hip:
    """What ROCm would show: device names by index, and how the processes end."""

    def __init__(self, bootstrap, monkeypatch, names, listing_crashes=False, crashing=()):
        self.mod, self.names, self.listing_crashes, self.crashing = bootstrap, names, listing_crashes, crashing
        self.runs, self.timeouts, self.listing_code = [], [], CRASH
        monkeypatch.setattr(bootstrap, "_run_probe", self.run)

    def run(self, cmd, timeout, env=None):
        visible = (env or self.mod.os.environ).get("HIP_VISIBLE_DEVICES")
        script = "check" if cmd[2] == self.mod._GPU_CHECK else "list"
        self.runs.append((script, visible))
        self.timeouts.append(timeout)
        assert script == "list" or visible is not None or len(self.names) == 1
        if script == "check":
            name = self.names[int(visible)]
            return (0, self.mod._GPU_PROBE_OK) if cmd[3] in ("", name) and name != IGPU else (CRASH, "")
        if visible is None:
            if self.listing_crashes:
                return self.listing_code, ""
            computes = len(self.names) == 1 and self.mod.re.search(cmd[3], self.names[0])
            return 0, _names(*self.names) + (self.mod._GPU_PROBE_OK if computes else "")
        number = int(visible)
        if number in self.crashing:
            return CRASH, ""
        return (0, _names(self.names[number])) if number < len(self.names) else (1, _names() + "RuntimeError: No HIP GPUs")


def _start(bootstrap, engine="omnivoice", **config):
    config = Config(tts_backend=engine, **config)
    bootstrap.STATE_DIR.mkdir(parents=True, exist_ok=True)
    cache = bootstrap.install_state.detection_path(bootstrap.STATE_DIR)
    cache.write_text(json.dumps({"backend": "rocm_win"}), encoding="utf-8")
    bootstrap.step_deps(config, _detection(bootstrap))
    return config, json.loads(cache.read_text(encoding="utf-8"))


@pytest.mark.parametrize("names, chosen", [
    ([CARD, IGPU], "0"),
    ([IGPU, CARD], "1"),
    (["AMD Radeon RX 7600", CARD], "1"),
    ([IGPU, "amd  radeon rx 9070 xt"], "1"),
    ([IGPU, "AMD Radeon RX 9070"], "1"),
])
def test_only_the_card_is_visible_to_the_check_the_download_and_the_server(bootstrap, monkeypatch, names, chosen):
    hip = _Hip(bootstrap, monkeypatch, names)
    config, detection = _start(bootstrap)

    assert hip.runs == [("list", None), ("check", chosen)]
    assert detection == {"backend": "rocm_win", "hip_device": chosen, "device_chips": ["gfx1201"]}
    assert ("boot.gpu_selected", "info") in bootstrap.logs
    seen = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env, **_k: seen.append(env["HIP_VISIBLE_DEVICES"]) or 0)
    bootstrap.step_model(config, "rocm_win")
    bootstrap.step_serve(config, "rocm_win")
    assert seen == [chosen, chosen]


@pytest.mark.parametrize("names, crashing, runs, chosen", [
    ([CARD, IGPU], (1,), ["0", "1", "2"], "0"),
    ([IGPU, CARD], (0,), ["0", "1", "2"], "1"),
])
@pytest.mark.parametrize("listing_code", [CRASH, None])
def test_a_dead_listing_still_finds_the_card(bootstrap, monkeypatch, names, crashing, runs, chosen, listing_code):
    hip = _Hip(bootstrap, monkeypatch, names, listing_crashes=True, crashing=crashing)
    hip.listing_code = listing_code
    _, detection = _start(bootstrap)
    assert hip.runs == [("list", None), *(("list", n) for n in runs), ("check", chosen)]
    assert hip.timeouts == [180.0, 30.0, 30.0, 30.0, 180.0]
    assert detection["hip_device"] == chosen


def test_a_crash_while_listing_without_any_card_is_reported_as_the_crash(bootstrap, monkeypatch):
    _Hip(bootstrap, monkeypatch, [IGPU], listing_crashes=True, crashing=(0,))
    with pytest.raises(bootstrap.FatalError) as err:
        _start(bootstrap)
    assert err.value.message.key == "boot.gpu_probe_crashed"
    assert "HIP_VISIBLE_DEVICES" not in bootstrap.os.environ


@pytest.mark.parametrize("names", [[IGPU], [IGPU, "AMD Radeon RX 6800 XT"]])
def test_without_a_supported_card_nothing_computes(bootstrap, monkeypatch, names):
    hip = _Hip(bootstrap, monkeypatch, names)
    with pytest.raises(bootstrap.FatalError) as err:
        _start(bootstrap)
    assert err.value.message.key == "boot.gpu_probe_failed"
    assert ", ".join(names) in err.value.message
    assert hip.runs == [("list", None)]

    config, detection = _start(bootstrap, "xtts")
    assert config.gpu_backend == "cpu"
    assert detection["hip_device"] is None


def test_a_card_of_the_installed_chip_beats_another_supported_card(bootstrap, monkeypatch):
    hip = _Hip(bootstrap, monkeypatch, ["AMD Radeon RX 7900 XTX", "AMD Radeon RX 9070"])
    _start(bootstrap)
    assert hip.runs[-1] == ("check", "1")


def test_a_chip_set_by_hand_chooses_between_two_cards(bootstrap, monkeypatch):
    hip = _Hip(bootstrap, monkeypatch, ["AMD Radeon RX 7900 XTX", CARD])
    monkeypatch.setattr(bootstrap.gpu_detect, "_gpu_names", lambda: hip.names)
    config = Config(tts_backend="omnivoice")
    config.rocm_windows = dict(config.rocm_windows, device="gfx1201")
    det = bootstrap.gpu_detect._rocm_windows_detection(config, "AMD Radeon RX 7900 XTX")
    bootstrap.step_deps(config, det)
    assert hip.runs[-1] == ("check", "1")


def test_a_forced_backend_tries_a_single_unlisted_card(bootstrap, monkeypatch):
    hip = _Hip(bootstrap, monkeypatch, ["AMD Radeon RX 6800 XT"])
    _, detection = _start(bootstrap, gpu_backend="rocm_win")
    assert hip.runs == [("list", None)]
    assert detection["hip_device"] == "0"


@pytest.mark.parametrize("var", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
def test_a_choice_of_the_user_is_kept(bootstrap, monkeypatch, var):
    monkeypatch.setenv(var, "1")
    calls = []
    monkeypatch.setattr(bootstrap, "_run_probe", lambda cmd, *a: calls.append(cmd[2:]) or (0, bootstrap._GPU_PROBE_OK))
    _, detection = _start(bootstrap)
    assert calls == [[bootstrap._GPU_CHECK, ""]]
    assert bootstrap.os.environ[var] == "1"
    assert ("boot.gpu_visible_by_user", "info") in bootstrap.logs
    assert detection["hip_device"] == "1"


def test_the_choice_survives_a_rebuild_after_the_check(bootstrap, monkeypatch):
    _existing_venv(bootstrap, "omnivoice", "deps-omnivoice", "engine-omnivoice")
    monkeypatch.setattr(bootstrap, "_foundation_problem", lambda *a: "transformers verification failed")
    hip = _Hip(bootstrap, monkeypatch, [IGPU, CARD])
    _start(bootstrap)
    assert "venv" in bootstrap.events
    assert hip.runs == [("list", None), ("check", "1")]
    assert bootstrap.os.environ["HIP_VISIBLE_DEVICES"] == "1"


FAKE_TORCH = """
import json, os
DEVICES = json.loads(os.environ["FAKE_DEVICES"])
if os.environ.get("HIP_VISIBLE_DEVICES"):
    DEVICES = DEVICES[int(os.environ["HIP_VISIBLE_DEVICES"]):][:1]
class cuda:
    device_count = staticmethod(lambda: len(DEVICES))
    @staticmethod
    def get_device_name(i):
        if i >= len(DEVICES):
            raise RuntimeError("No HIP GPUs are available")
        return DEVICES[i]
class _T(float):
    __add__ = lambda self, other: _T(float(self) + other)
    item = lambda self: float(self)
def ones(n, device):
    print("COMPUTED on", DEVICES[0])
    return _T(1.0)
"""


def _real_run(bootstrap, monkeypatch, tmp_path, devices, script, arg, visible=""):
    (tmp_path / "torch.py").write_text(FAKE_TORCH, encoding="utf-8")
    monkeypatch.setattr(bootstrap.procutil, "IS_WINDOWS", sys.platform == "win32")
    env = {**bootstrap.os.environ, "PYTHONPATH": str(tmp_path), "FAKE_DEVICES": json.dumps(devices)}
    if visible:
        env["HIP_VISIBLE_DEVICES"] = visible
    return bootstrap._run_probe([sys.executable, "-c", script, arg], 60.0, env)


@pytest.mark.parametrize("devices, supported, computes", [
    ([CARD], "RX 9", True),
    ([IGPU], "RX 9", False),
    ([IGPU], "", True),
    ([CARD, IGPU], "RX 9", False),
    ([CARD, IGPU], "", False),
])
def test_the_listing_script_computes_only_on_a_single_allowed_device(
    bootstrap, monkeypatch, tmp_path, devices, supported, computes
):
    code, output = _real_run(bootstrap, monkeypatch, tmp_path, devices, bootstrap._GPU_LIST, supported)
    assert code == 0
    assert bootstrap._device_names(output) == devices
    assert ("COMPUTED" in output, bootstrap._GPU_PROBE_OK in output) == (computes, computes)


def test_the_listing_script_reports_an_empty_system_with_torchs_own_error(bootstrap, monkeypatch, tmp_path):
    code, output = _real_run(bootstrap, monkeypatch, tmp_path, [], bootstrap._GPU_LIST, "")
    assert code == 1
    assert bootstrap._device_names(output) == []
    assert output.strip().endswith("No HIP GPUs are available")


@pytest.mark.parametrize("visible, right", [("1", True), ("0", False)])
def test_the_check_script_computes_only_on_the_expected_device(bootstrap, monkeypatch, tmp_path, visible, right):
    code, output = _real_run(bootstrap, monkeypatch, tmp_path, [IGPU, CARD], bootstrap._GPU_CHECK, CARD, visible)
    assert (code == 0, f"COMPUTED on {CARD}" in output) == (right, right)
    assert f"COMPUTED on {IGPU}" not in output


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
