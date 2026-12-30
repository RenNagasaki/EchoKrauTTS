"""A server that dies before ``ready`` must say so, once, with its exit code."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
READY = '{"event": "ready", "host": "h", "port": 1}'
FATAL = '{"event": "error", "message": "port in use", "fatal": true}'
MINOR = '{"event": "error", "message": "one job failed", "fatal": false}'


@pytest.fixture
def bootstrap(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "bootstrap_serve_exit_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_venv_python", lambda *_a: Path(sys.executable))
    return mod


def _serve(bootstrap, monkeypatch, lines: list[str], code: int):
    """step_serve with a real child process in place of uvicorn."""
    child = f"import sys\nfor line in {lines!r}: print(line)\nsys.exit({code})"
    forward = bootstrap._popen_forward
    monkeypatch.setattr(
        bootstrap, "_popen_forward", lambda cmd, env, **k: forward([sys.executable, "-c", child], env, **k)
    )
    return bootstrap.step_serve(Config(tts_backend="f5"))


def _fatal_events(out: str) -> list[dict]:
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    return [e for e in events if e["event"] == "error" and e["fatal"]]


@pytest.mark.parametrize("lines", [[], ["not json", "[1]", MINOR]])
def test_a_silent_death_becomes_one_fatal_event_with_the_exit_code(bootstrap, monkeypatch, capsys, lines):
    assert _serve(bootstrap, monkeypatch, lines, 3) == 3
    (event,) = _fatal_events(capsys.readouterr().out)
    assert event["key"] == "boot.server_died"
    assert " 3 " in event["message"]


@pytest.mark.parametrize("lines, code, fatal", [
    ([FATAL], 3, ["port in use"]),
    ([READY], 3, []),
    ([], 0, []),
])
def test_nothing_is_added_when_the_host_already_knows(bootstrap, monkeypatch, capsys, lines, code, fatal):
    assert _serve(bootstrap, monkeypatch, lines, code) == code
    assert [e["message"] for e in _fatal_events(capsys.readouterr().out)] == fatal


@pytest.mark.parametrize("windows, code, signed, text, crash", [
    (True, 3221225477, -1073741819, "0xC0000005", True),
    (True, 75, 75, "75", False),
    (True, 1, 1, "1", False),
    (False, -11, -11, "-11", True),
    (False, 75, 75, "75", False),
])
def test_exit_codes_reach_the_host_unharmed(bootstrap, monkeypatch, windows, code, signed, text, crash):
    monkeypatch.setattr(bootstrap.procutil, "IS_WINDOWS", windows)
    assert bootstrap._signed_exit_code(code) == signed
    assert bootstrap._exit_code_text(code) == text
    assert bootstrap._is_native_crash(code) is crash


def test_a_crashed_server_leaves_a_trace_and_its_real_code(bootstrap, monkeypatch):
    envs = []
    monkeypatch.delenv("PYTHONFAULTHANDLER", raising=False)
    monkeypatch.setattr(bootstrap.procutil, "IS_WINDOWS", True)
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env, **_k: envs.append(env) or 0xC0000005)
    assert bootstrap.step_serve(Config(tts_backend="f5")) == -1073741819
    assert envs[0]["PYTHONFAULTHANDLER"] == "1"


def test_a_failed_model_download_names_its_exit_code(bootstrap, monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap, "STATE_DIR", tmp_path)
    monkeypatch.setattr(bootstrap.procutil, "IS_WINDOWS", True)
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda *a, **k: 0xC0000005)
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_model(Config(tts_backend="xtts"))
    assert "0xC0000005" in err.value.message


def test_both_start_paths_keep_an_unread_answer_open_for_ten_minutes(bootstrap, monkeypatch):
    commands = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env, **k: commands.append(cmd) or 0)
    bootstrap.step_serve(Config(tts_backend="f5"))
    (cmd,) = commands
    assert cmd[cmd.index("--timeout-keep-alive") + 1] == "600"

    entrypoint = (WRAPPER_ROOT.parent / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
    serve = entrypoint.replace("\\\n", " ").split("-m uvicorn", 1)[1].splitlines()[0].split()
    assert serve[serve.index("--timeout-keep-alive") + 1] == "600"
