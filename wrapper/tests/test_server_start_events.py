"""What the server tells the host while starting: missing voices, a failed engine."""

from __future__ import annotations

import json

import pytest
from conftest import make_engine
from fastapi.testclient import TestClient

from src import i18n
from src.server import create_app


def _events(out: str) -> list[dict]:
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def _start(capsys, config) -> list[dict]:
    capsys.readouterr()
    with TestClient(create_app(config=config, engine=make_engine(config))):
        pass
    return _events(capsys.readouterr().out)


def test_a_start_without_voices_warns_once_with_the_voice_pack_link(config, capsys):
    for path in config.samples_path.iterdir():
        path.unlink()
    warnings = [e for e in _start(capsys, config) if e.get("key") == "server.no_samples"]
    assert [w["level"] for w in warnings] == ["warning"]
    assert "https://github.com/RenNagasaki/Echokraut/releases" in warnings[0]["message"]
    assert str(config.samples_path) in warnings[0]["message"]


def test_a_start_with_voices_does_not_warn(config, capsys):
    assert "server.no_samples" not in [e.get("key") for e in _start(capsys, config)]


def test_an_unreadable_samples_folder_does_not_stop_the_start(config, capsys, monkeypatch):
    def unreadable(_config):
        raise PermissionError("denied")

    monkeypatch.setattr("src.server.voicepack.has_samples", unreadable)
    assert [e["event"] for e in _start(capsys, config)].count("ready") == 1


@pytest.mark.parametrize("localized, key", [(True, "engine.gpu_only_failed"), (False, "server.engine_failed")])
def test_a_failed_engine_start_sends_its_reason(config, capsys, monkeypatch, localized, key):
    engine = make_engine(config)
    reason = "CUDA is out of memory"
    message = i18n.t(key, name="Qwen", device="cuda", backend="rocm_win", reason=reason) if localized else reason

    async def fail():
        raise RuntimeError(message)

    monkeypatch.setattr(engine, "start", fail)
    capsys.readouterr()
    with pytest.raises(RuntimeError):
        with TestClient(create_app(config=config, engine=engine)):
            pass
    (fatal,) = [e for e in _events(capsys.readouterr().out) if e["event"] == "error"]
    assert fatal["fatal"] is True
    assert fatal["key"] == key
    assert reason in fatal["message"]
