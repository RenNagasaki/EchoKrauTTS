"""step_uv installs exactly the pinned uv, whatever uv the machine already has.

uv 0.14.0 refuses AMD's ROCm wheels, and the plugin's installer drops the newest
uv at ``.uv/uv.exe``: taking over any uv found broke every new AMD install.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = WRAPPER_ROOT.parent


@pytest.fixture
def bootstrap(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "bootstrap_uv_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "UV_DIR", tmp_path / ".uv")
    monkeypatch.setattr(mod, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(mod, "_platform_key", lambda: "linux")
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
    return mod


def _zip(content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("uvx.exe", b"other")
        zf.writestr("uv.exe", content)
    return buffer.getvalue()


def _tar(content: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tf:
        info = tarfile.TarInfo("uv-x86_64-unknown-linux-gnu/uv")
        info.size = len(content)
        tf.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _serve(bootstrap, monkeypatch, platform: str, archive: bytes, trusted: bool = True) -> list[str]:
    urls: list[str] = []

    def download(url, dest, *_a):
        urls.append(url)
        dest.write_bytes(archive)

    asset, inner, sha = bootstrap.UV_ASSETS[platform]
    if trusted:
        sha = hashlib.sha256(archive).hexdigest()
    monkeypatch.setitem(bootstrap.UV_ASSETS, platform, (asset, inner, sha))
    monkeypatch.setattr(bootstrap, "_platform_key", lambda: platform)
    monkeypatch.setattr(bootstrap, "_download", download)
    return urls


def _put_on_path(bootstrap, monkeypatch, tmp_path, version: str) -> None:
    found = tmp_path / "path" / "uv"
    found.parent.mkdir()
    found.write_bytes(f"uv from PATH {version}".encode())
    monkeypatch.setattr(bootstrap.shutil, "which", lambda _name: str(found))
    monkeypatch.setattr(bootstrap.procutil, "try_run", lambda cmd, **_k: f"uv {version} (abc 2026-12-16)\n")


@pytest.mark.parametrize("platform, inner, pack", [("win", "uv.exe", _zip), ("linux", "uv", _tar)])
def test_an_unpinned_uv_and_its_marker_do_not_stop_the_pinned_one(
    bootstrap, monkeypatch, tmp_path, platform, inner, pack
):
    old = tmp_path / ".uv" / inner
    old.parent.mkdir()
    old.write_bytes(b"uv 0.14.0")
    bootstrap._mark_done("uv")
    urls = _serve(bootstrap, monkeypatch, platform, pack(b"pinned"))

    bootstrap.step_uv()

    asset = bootstrap.UV_ASSETS[platform][0]
    assert urls == [f"https://github.com/astral-sh/uv/releases/download/0.13.17/{asset}"]
    assert bootstrap._uv_path() == tmp_path / ".uv" / "0.13.17" / inner
    assert bootstrap._uv_path().read_bytes() == b"pinned"
    assert old.read_bytes() == b"uv 0.14.0"
    assert sorted(p.name for p in (tmp_path / ".uv").iterdir()) == ["0.13.17", inner]


def test_the_pinned_uv_is_not_fetched_twice(bootstrap, monkeypatch):
    urls = _serve(bootstrap, monkeypatch, "linux", _tar(b"pinned"))
    bootstrap.step_uv()
    bootstrap.step_uv()
    assert len(urls) == 1


def test_a_uv_on_path_is_reused_when_it_is_the_pinned_version(bootstrap, monkeypatch, tmp_path):
    urls = _serve(bootstrap, monkeypatch, "linux", _tar(b"pinned"))
    _put_on_path(bootstrap, monkeypatch, tmp_path, "0.13.17")
    bootstrap.step_uv()
    assert urls == []
    assert bootstrap._uv_path().read_bytes() == b"uv from PATH 0.13.17"


def test_another_uv_on_path_is_ignored(bootstrap, monkeypatch, tmp_path):
    urls = _serve(bootstrap, monkeypatch, "linux", _tar(b"pinned"))
    _put_on_path(bootstrap, monkeypatch, tmp_path, "0.14.0")
    bootstrap.step_uv()
    assert len(urls) == 1
    assert bootstrap._uv_path().read_bytes() == b"pinned"


def test_a_uv_on_path_that_cannot_be_copied_does_not_stop_the_install(bootstrap, monkeypatch, tmp_path):
    urls = _serve(bootstrap, monkeypatch, "linux", _tar(b"pinned"))
    monkeypatch.setattr(bootstrap.shutil, "which", lambda _name: str(tmp_path / "gone" / "uv"))
    bootstrap.step_uv()
    assert len(urls) == 1
    assert bootstrap._uv_path().read_bytes() == b"pinned"


def test_a_briefly_locked_uv_is_moved_on_a_later_try(bootstrap, monkeypatch):
    _serve(bootstrap, monkeypatch, "linux", _tar(b"pinned"))
    replace, tries, waits = os.replace, [], []

    def locked_twice(src, dst):
        tries.append(dst)
        if len(tries) < 3:
            raise PermissionError("in use")
        replace(src, dst)

    monkeypatch.setattr(bootstrap.os, "replace", locked_twice)
    monkeypatch.setattr(bootstrap.time, "sleep", waits.append)
    bootstrap.step_uv()
    assert bootstrap._uv_path().read_bytes() == b"pinned"
    assert waits == [0.5, 1.0]


def test_a_changed_download_is_refused_and_removed(bootstrap, monkeypatch, tmp_path):
    _serve(bootstrap, monkeypatch, "linux", _tar(b"evil"), trusted=False)
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_uv()
    assert err.value.message.key == "boot.checksum_failed"
    assert list((tmp_path / ".uv").iterdir()) == []


def test_all_four_places_pin_the_same_uv(bootstrap):
    win = (WRAPPER_ROOT / "bootstrap" / "install_win.ps1").read_text(encoding="utf-8")
    linux = (WRAPPER_ROOT / "bootstrap" / "install_linux.sh").read_text(encoding="utf-8")
    docker = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    pinned = bootstrap.UV_VERSION
    assert re.findall(r'\$uvVersion = "(.+?)"', win) == [pinned]
    assert re.findall(r'^UV_VERSION="(.+?)"', linux, re.M) == [pinned]
    assert re.findall(r"^ARG UV_VERSION=(\S+)", docker, re.M) == [pinned]
    assert re.findall(r'\$uvSha256 = "(.+?)"', win) == [bootstrap.UV_ASSETS["win"][2]]
    assert re.findall(r'^UV_SHA256="(.+?)"', linux, re.M) == [bootstrap.UV_ASSETS["linux"][2]]


# ------------------------------------------------------------ install_linux.sh
def _run_starter(tmp_path, *, path_version: str, sha: str | None = None):
    """Run the real script with a fake uv on PATH and a fake curl."""
    root = tmp_path / "wrapper"
    (root / "bootstrap").mkdir(parents=True)
    archive = tmp_path / "uv.tar.gz"
    archive.write_bytes(_tar(b'#!/bin/sh\necho "downloaded $*"\n'))
    digest = sha or hashlib.sha256(archive.read_bytes()).hexdigest()
    text = (WRAPPER_ROOT / "bootstrap" / "install_linux.sh").read_text(encoding="utf-8")
    text = re.sub(r'^UV_SHA256=".+?"', f'UV_SHA256="{digest}"', text, flags=re.M)
    script = root / "bootstrap" / "install_linux.sh"
    script.write_text(text, encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    hasher = "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest(), '-')"
    tools = {
        "uv": f'[ "$1" = --version ] && echo "uv {path_version} (abc)" || echo "from-path $*"',
        "curl": f'for last; do :; done; cp "{archive}" "$last"',
        "sha256sum": f'"{sys.executable}" -c "{hasher}" "$1"',
    }
    for name, body in tools.items():
        tool = bin_dir / name
        tool.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        tool.chmod(0o755)
    result = subprocess.run(
        ["bash", str(script), "--start"],
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True, text=True, timeout=60,
    )
    return result, root / ".uv"


needs_bash = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="needs a POSIX shell")


@needs_bash
@pytest.mark.parametrize("path_version, runs", [("0.13.17", "from-path"), ("0.14.0", "downloaded")])
def test_the_linux_starter_runs_only_the_pinned_uv(tmp_path, path_version, runs):
    result, uv_dir = _run_starter(tmp_path, path_version=path_version)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(f"{runs} run --no-project --python 3.11")
    assert result.stdout.rstrip().endswith("--start")
    assert [p.name for p in uv_dir.iterdir()] == ["0.13.17"]


@needs_bash
def test_the_linux_starter_refuses_a_changed_download(tmp_path):
    result, uv_dir = _run_starter(tmp_path, path_version="0.14.0", sha="0" * 64)
    assert result.returncode == 1
    assert "Checksum mismatch" in result.stderr
    assert list((uv_dir / "0.13.17").iterdir()) == []
