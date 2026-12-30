"""The native-Windows ROCm install path in ``step_deps``.

It cannot run on this machine (it needs a supported AMD GPU on Windows), so
these tests pin the uv command sequence and run the venv checks against a
site-packages folder made of metadata only.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src import gpu_detect
from src.config import Config
from src.gpu_detect import Detection, TORCH_INDEX

WRAPPER_ROOT = Path(__file__).resolve().parent.parent


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location(
        "bootstrap_rocm_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bootstrap(monkeypatch):
    mod = _load_bootstrap()
    # Never touch the disk or the network: record the uv calls instead.
    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "_run_uv", lambda args, *_a, **_k: calls.append(list(args)))
    monkeypatch.setattr(mod, "_is_done", lambda _step: False)
    monkeypatch.setattr(mod, "_mark_done", lambda _step: None)
    monkeypatch.setattr(mod, "_venv_python", lambda *_a: Path("py"))
    monkeypatch.setattr(mod, "_platform_key", lambda: "win")
    monkeypatch.setattr(mod.procutil, "run", lambda *_a, **_k: subprocess.CompletedProcess([], 0, "", ""))
    # One stub for the whole verification block: these tests pin the INSTALL
    # shape, and the block's own composition is covered in test_bootstrap_repair.
    monkeypatch.setattr(mod, "_verify_group", lambda *_a, **_k: None)
    monkeypatch.setattr(mod.ndjson, "progress", lambda *_a, **_k: None)
    mod._recorded_calls = calls
    return mod


CARD = "AMD Radeon RX 9070 XT"
INDEX = "https://repo.amd.com/rocm/whl-multi-arch/"
TORCH = "2.12.0+rocm7.14.0"
PACKAGES = [
    f"torch[device-gfx1201]=={TORCH}",
    "torchaudio==2.11.0+rocm7.14.0",
    "torchvision[device-gfx1201]==0.27.0+rocm7.14.0",
]


def _rocm_win_detection(config: Config) -> Detection:
    return gpu_detect._rocm_windows_detection(config, CARD)


def _torch_calls(calls):
    return [c for c in calls if any(a.startswith("torch") and "==" in a for a in c)]


def test_venv_uses_the_backends_python_not_the_configured_one(bootstrap):
    config = Config()  # python_version stays 3.11
    bootstrap.step_deps(config, _rocm_win_detection(config))
    venv_cmd = next(c for c in bootstrap._recorded_calls if c[0] == "venv")
    assert venv_cmd[venv_cmd.index("--python") + 1] == "3.12"
    assert config.python_version == "3.11"


def test_both_torch_installs_ask_amds_index_for_the_cards_kernels(bootstrap):
    config = Config()
    bootstrap.step_deps(config, _rocm_win_detection(config))
    calls = _torch_calls(bootstrap._recorded_calls)
    # Re-pinned after the engine install: f5-tts/coqui can pull a stock torch.
    assert calls == [["pip", "install", "--python", "py", *PACKAGES, "--index-url", INDEX]] * 2
    assert "repo.radeon.com" not in str(bootstrap._recorded_calls)


# ---------------------------------------------------- the check of the build
@pytest.mark.parametrize("found, expected, right", [
    ("2.12.0+rocm7.14.0", TORCH, True),
    ("2.12.0+rocm7.14.1", TORCH, False),
    ("2.12.0+cpu", TORCH, False),
    ("2.12.0", TORCH, False),
    ("2.9.1+rocm7.2.1", TORCH, False),
    ("2.7.0+cu128", "2.7.0", True),
    ("2.7.0", "2.7.0", True),
    ("2.7.1+cu128", "2.7.0", False),
])
def test_the_torch_check_compares_the_build_where_one_is_pinned(bootstrap, monkeypatch, found, expected, right):
    answer = json.dumps({"v": found, "codec": False})
    monkeypatch.setattr(bootstrap.procutil, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, answer, ""))
    problem = bootstrap._problem_of(bootstrap._verify_torch, "py", Config(), expected)
    assert (problem is None) is right


# --------------------------------------------- kernel packages in the venv
def _dist(site: Path, name: str, version: str, *requires: str) -> None:
    folder = site / f"{name.replace('-', '_')}-{version}.dist-info"
    folder.mkdir(parents=True)
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}", *(f"Requires-Dist: {r}" for r in requires)]
    (folder / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")


KERNELS = {
    "amd-torch-device-gfx1201": TORCH, "amd-torch-device-gfx12-0": TORCH, "rocm-sdk-device-gfx1201": "7.14.0",
}


def _site(tmp_path: Path, kernels: dict[str, str]) -> Path:
    """The metadata AMD's wheels carry (read from the wheels on 2026-12-30)."""
    site = tmp_path / "site"
    _dist(
        site, "torch", TORCH, "rocm[libraries]==7.14.0",
        f'amd-torch-device-gfx1100 == {TORCH}; extra == "device-gfx1100"',
        f'amd-torch-device-gfx1201 == {TORCH}; extra == "device-gfx1201"',
        f'amd-torch-device-gfx12-0 == {TORCH}; extra == "device-gfx1201"',
    )
    for name, version in kernels.items():
        needs = [f"torch == {TORCH}", "rocm-sdk-device-gfx1201 == 7.14.0"] if name == "amd-torch-device-gfx1201" else []
        _dist(site, name, version, *needs)
    return site


def _packages_problem(monkeypatch, tmp_path, kernels, gpu_name=CARD, **settings):
    mod = _load_bootstrap()
    monkeypatch.setenv("PYTHONPATH", str(_site(tmp_path, kernels)))
    config = Config()
    config.rocm_windows = dict(config.rocm_windows, **settings)
    return mod._device_packages_problem(config, gpu_detect._rocm_windows_detection(config, gpu_name), sys.executable)


def test_complete_kernel_packages_are_no_problem(monkeypatch, tmp_path):
    assert _packages_problem(monkeypatch, tmp_path, KERNELS) == ""


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_every_missing_kernel_package_is_named(monkeypatch, tmp_path, name):
    kernels = {k: v for k, v in KERNELS.items() if k != name}
    assert _packages_problem(monkeypatch, tmp_path, kernels) == f"{name} missing"


def test_a_kernel_package_of_another_release_is_named(monkeypatch, tmp_path):
    kernels = dict(KERNELS, **{"rocm-sdk-device-gfx1201": "7.14.1"})
    assert _packages_problem(monkeypatch, tmp_path, kernels) == "rocm-sdk-device-gfx1201 7.14.1 instead of 7.14.0"


def test_a_swapped_card_misses_its_kernels(monkeypatch, tmp_path):
    problem = _packages_problem(monkeypatch, tmp_path, KERNELS, gpu_name="AMD Radeon RX 7900 XTX")
    assert problem == "amd-torch-device-gfx1100 missing"


def test_without_a_card_name_one_complete_chip_is_enough(monkeypatch, tmp_path):
    assert _packages_problem(monkeypatch, tmp_path, KERNELS, gpu_name="") == ""


def test_a_configured_chip_counts_also_without_a_card_name(monkeypatch, tmp_path):
    problem = _packages_problem(monkeypatch, tmp_path, KERNELS, gpu_name="", device="gfx1100")
    assert problem == "amd-torch-device-gfx1100 missing"


# --------------------------------------------------------- interrupted runs
class _FakeVenv:
    """A venv that remembers what uv put into it and can die in the middle."""

    def __init__(self, mod, monkeypatch, tmp_path) -> None:
        self.mod, self.torch, self.kernels, self.engine = mod, None, False, False
        self.calls: list[str] = []
        self.die_at = None
        monkeypatch.setattr(mod, "STATE_DIR", tmp_path / ".state")
        monkeypatch.setattr(mod, "VENV_DIR", tmp_path / ".venv")
        monkeypatch.setattr(mod, "WRAPPER_ROOT", tmp_path)
        monkeypatch.setattr(mod, "_platform_key", lambda: "win")
        monkeypatch.setattr(mod, "_run_uv", self.uv)
        monkeypatch.setattr(mod.procutil, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""))
        monkeypatch.setattr(mod, "_verify_torch", self.verify_torch)
        monkeypatch.setattr(mod, "_foundation_problem", lambda *a: None if self.torch == TORCH else "wrong torch")
        monkeypatch.setattr(mod, "_verify_group", lambda *a, **k: None)
        monkeypatch.setattr(mod, "_engine_problem", lambda *a: None)
        monkeypatch.setattr(mod, "_device_packages_problem", lambda *a: "" if self.kernels else "kernels missing")
        monkeypatch.setattr(mod, "_try_gpu", self.try_gpu)
        monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
        monkeypatch.setattr(mod.ndjson, "log", lambda *a, **k: None)
        self.gpu_works = True

    def verify_torch(self, *_a):
        if self.torch != TORCH:
            raise self.mod.FatalError("wrong torch")

    def try_gpu(self, *_a):
        self.calls.append("gpu")
        return (0, self.mod._GPU_PROBE_OK, None, "0") if self.gpu_works and self.kernels else (1, "no kernels", None, "")

    def uv(self, args, *_):
        if args[0] == "venv":
            step = "venv"
        elif PACKAGES[0] in args:
            step = "torch --reinstall" if "--reinstall" in args else "torch"
        else:
            step = "engine" if "omnivoice==0.2.1" in args else "base"
        self.calls.append(step)
        if step == "venv":
            self.torch, self.kernels, self.engine = None, False, False
            python = self.mod._venv_python("omnivoice")
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("", encoding="utf-8")
        elif step.startswith("torch"):
            self.torch = TORCH
        if self.die_at == len(self.calls):
            raise KeyboardInterrupt
        if step.startswith("torch"):
            self.kernels = True
        elif step == "engine":
            self.engine = True

    def start(self):
        self.calls.clear()
        config = Config(tts_backend="omnivoice")
        self.mod.step_deps(config, _rocm_win_detection(config))

    def markers(self):
        return sorted(p.stem for p in self.mod.STATE_DIR.glob("*.done"))


DONE = ["deps-omnivoice", "engine-omnivoice", "torch-omnivoice"]


@pytest.fixture
def venv(monkeypatch, tmp_path):
    return _FakeVenv(_load_bootstrap(), monkeypatch, tmp_path)


@pytest.mark.parametrize("die_at", [1, 2, 3, 4, 5])
def test_an_update_killed_at_any_uv_call_is_finished_by_the_next_start(venv, die_at):
    python = venv.mod._venv_python("omnivoice")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    venv.torch, venv.engine = "2.9.1+rocm7.2.1", True
    for name in ("deps-omnivoice", "engine-omnivoice"):
        venv.mod._mark_done(name)

    venv.die_at = die_at
    with pytest.raises(KeyboardInterrupt):
        venv.start()
    assert venv.calls == ["venv", "torch", "base", "engine", "torch"][:die_at]
    assert "deps-omnivoice" not in venv.markers()

    venv.die_at = None
    venv.start()
    assert (venv.torch, venv.kernels, venv.engine) == (TORCH, True, True)
    assert venv.markers() == DONE

    venv.start()
    assert venv.calls == ["gpu"]


def test_half_written_kernels_are_reinstalled_before_the_gpu_is_judged(venv):
    venv.die_at = 2
    with pytest.raises(KeyboardInterrupt):
        venv.start()
    venv.die_at = None
    venv.start()
    assert venv.calls[:2] == ["torch --reinstall", "gpu"]
    assert venv.calls.count("torch --reinstall") == 1


def test_a_swapped_card_gets_its_kernels_in_place_and_survives_a_kill(venv):
    venv.start()
    venv.kernels = False
    venv.die_at = 1
    with pytest.raises(KeyboardInterrupt):
        venv.start()
    assert venv.calls == ["torch"]
    venv.die_at = None
    venv.start()
    assert venv.calls == ["torch --reinstall", "gpu"]


def test_a_failed_gpu_check_does_not_reinstall_on_every_start(venv):
    venv.gpu_works = False
    for expected in (["venv", "torch", "base", "engine", "torch", "gpu"], ["gpu"]):
        with pytest.raises(venv.mod.FatalError):
            venv.start()
        assert venv.calls == expected


def test_the_engine_carries_the_transformers_pin(bootstrap):
    config = Config(tts_backend="xtts")
    bootstrap.step_deps(config, _rocm_win_detection(config))
    engine_cmds = [
        c
        for c in bootstrap._recorded_calls
        if any(a == "coqui-tts" for a in c)
    ]
    assert len(engine_cmds) == 1
    assert config.transformers_constraint in engine_cmds[0]


def test_index_based_backends_are_unchanged(bootstrap):
    config = Config()
    det = Detection(
        backend="cuda", device="cuda", torch_index_url=TORCH_INDEX["cu128"]
    )
    bootstrap.step_deps(config, det)
    installs = [c for c in bootstrap._recorded_calls if c[:2] == ["pip", "install"]]
    torch_cmds = [c for c in installs if any(a.startswith("torch==") for a in c)]
    assert len(torch_cmds) == 2  # install + re-pin
    for cmd in torch_cmds:
        assert "--index-url" in cmd
        assert f"torch=={config.torch_version}" in cmd
    venv_cmd = next(c for c in bootstrap._recorded_calls if c[0] == "venv")
    assert venv_cmd[venv_cmd.index("--python") + 1] == config.python_version
