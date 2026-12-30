import pytest

from src import gpu_detect
from src.config import Config


@pytest.fixture
def cfg():
    return Config(max_workers=4, vram_reserve_gb=1.5, per_job_gb=3.0)


def _no_amd_no_intel(monkeypatch):
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", lambda: False)
    monkeypatch.setattr(gpu_detect, "_pci_vendor_present", lambda *a, **k: False)


def test_nvidia_blackwell_picks_cu128(monkeypatch, cfg):
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["12.0"] if field == "compute_cap" else ["24000"],
    )
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "cuda"
    assert det.device == "cuda"
    assert det.torch_index_url.endswith("cu128")


def test_nvidia_ampere_picks_cu126(monkeypatch, cfg):
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["8.6"] if field == "compute_cap" else ["8000"],
    )
    det = gpu_detect.detect_backend(cfg)
    assert det.torch_index_url.endswith("cu126")


def test_vram_clamp(monkeypatch, cfg):
    # 24 GB free, reserve 1.5, per-job 3 → floor(22.5/3)=7, clamped to cfg_max=4.
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["8.9"] if field == "compute_cap" else ["24576"],
    )
    det = gpu_detect.detect_backend(cfg)
    assert det.max_workers_hint == 4


def test_no_gpu_falls_back_to_cpu(monkeypatch, cfg):
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    _no_amd_no_intel(monkeypatch)
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "cpu"
    assert det.device == "cpu"
    assert det.max_workers_hint == 1


def test_amd_linux_rocm(monkeypatch, cfg):
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    monkeypatch.setattr(gpu_detect.procutil, "IS_WINDOWS", False)
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", lambda: True)
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "rocm"
    assert det.device == "cuda"  # HIP masquerades as CUDA


def test_amd_windows_directml(monkeypatch, cfg):
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    monkeypatch.setattr(gpu_detect.procutil, "IS_WINDOWS", True)
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", lambda: True)
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "dml"
    assert det.device == "dml"
    assert "torch-directml" in det.extra_packages
    assert det.max_workers_hint == 1


def test_intel_xpu(monkeypatch, cfg):
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", lambda: False)
    monkeypatch.setattr(
        gpu_detect, "_pci_vendor_present", lambda vendor, require_dgpu=False: vendor == "8086"
    )
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "xpu"
    assert det.device == "xpu"


def test_torch_index_override(monkeypatch):
    cfg = Config(torch_index_override="https://example/whl/custom")
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    _no_amd_no_intel(monkeypatch)
    det = gpu_detect.detect_backend(cfg)
    assert det.torch_index_url == "https://example/whl/custom"


# --------------------------------------------------------------- gpu_backend
def _probes_explode(monkeypatch):
    """Make every probe fail the test if it runs — forcing must not probe."""

    def boom(*_a, **_k):
        raise AssertionError("detection probe ran despite gpu_backend override")

    monkeypatch.setattr(gpu_detect, "_nvidia_query", boom)
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", boom)
    monkeypatch.setattr(gpu_detect, "_pci_vendor_present", boom)


def test_forced_rocm_skips_probing(monkeypatch, cfg):
    # The ROCm container case: no rocminfo, no /opt/rocm, no nvidia-smi — the
    # probes would answer "CPU" and the GPU would sit idle.
    _probes_explode(monkeypatch)
    cfg.gpu_backend = "rocm"
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "rocm"
    assert det.device == "cuda"  # HIP masquerades as CUDA
    assert det.torch_index_url == gpu_detect.TORCH_INDEX["rocm"]


def test_forced_cpu_beats_a_visible_nvidia_gpu(monkeypatch, cfg):
    # The inverse trap: a CPU-only build handed --gpus all still sees nvidia-smi.
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["12.0"] if field == "compute_cap" else ["24000"],
    )
    cfg.gpu_backend = "cpu"
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "cpu"
    assert det.device == "cpu"


def test_forced_backend_is_case_and_space_insensitive(monkeypatch, cfg):
    _probes_explode(monkeypatch)
    cfg.gpu_backend = "  ROCm "
    assert gpu_detect.detect_backend(cfg).backend == "rocm"


def test_forced_dml_carries_its_extra_package(monkeypatch, cfg):
    _probes_explode(monkeypatch)
    cfg.gpu_backend = "dml"
    det = gpu_detect.detect_backend(cfg)
    assert det.extra_packages == ["torch-directml"]
    # The shared default list must not be mutated by a caller appending to it.
    det.extra_packages.append("mutated")
    assert gpu_detect.detect_backend(cfg).extra_packages == ["torch-directml"]


def test_unknown_forced_backend_raises(monkeypatch, cfg):
    _probes_explode(monkeypatch)
    cfg.gpu_backend = "rocmm"
    with pytest.raises(ValueError, match="rocmm"):
        gpu_detect.detect_backend(cfg)


def test_forced_backend_still_honours_index_override(monkeypatch):
    _probes_explode(monkeypatch)
    cfg = Config(gpu_backend="rocm", torch_index_override="https://example/whl/custom")
    assert gpu_detect.detect_backend(cfg).torch_index_url == "https://example/whl/custom"


def test_auto_is_the_default_and_still_probes(monkeypatch, cfg):
    assert Config().gpu_backend == "auto"
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    _no_amd_no_intel(monkeypatch)
    assert gpu_detect.detect_backend(cfg).backend == "cpu"


# ----------------------------------------------------- native Windows ROCm
def _windows_amd(monkeypatch, gpu_names):
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    monkeypatch.setattr(gpu_detect.procutil, "IS_WINDOWS", True)
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", lambda: True)
    monkeypatch.setattr(gpu_detect, "_gpu_names", lambda: gpu_names)


def test_windows_amd_supported_card_picks_rocm(monkeypatch, cfg):
    _windows_amd(monkeypatch, ["AMD Radeon RX 7900 XTX"])
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "rocm_win"
    assert det.device == "cuda"  # HIP presents as CUDA on Windows too
    assert det.python_version == "3.12"
    assert det.torch_version == "2.12.0+rocm7.14.0"
    assert det.torch_index_url == "https://repo.amd.com/rocm/whl-multi-arch/"
    assert det.torch_packages == [
        "torch[device-gfx1100]==2.12.0+rocm7.14.0",
        "torchaudio==2.11.0+rocm7.14.0",
        "torchvision[device-gfx1100]==0.27.0+rocm7.14.0",
    ]
    assert det.gpu_name == "AMD Radeon RX 7900 XTX"


ALL_CHIPS = ["gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201"]


@pytest.mark.parametrize("name, chips", [
    ("AMD Radeon RX 9060 XT", ["gfx1200"]),
    ("AMD Radeon RX 9070 XT", ["gfx1201"]),
    ("AMD Radeon RX 9070 GRE", ["gfx1201"]),
    ("AMD Radeon AI PRO R9700", ["gfx1201"]),
    ("AMD Radeon RX 7900 GRE", ["gfx1100"]),
    ("AMD Radeon PRO W7900", ["gfx1100"]),
    ("AMD Radeon PRO W7800", ["gfx1100"]),
    ("AMD Radeon RX 7800 XT", ["gfx1101"]),
    ("AMD Radeon RX 7700 XT", ["gfx1101"]),
    ("AMD Radeon PRO W7700", ["gfx1101"]),
    ("AMD Radeon RX 7700S", ["gfx1102"]),
    ("AMD Radeon RX 7600", ["gfx1102"]),
    ("AMD Radeon PRO W7600", ["gfx1102"]),
    ("AMD Radeon PRO W7500", ["gfx1102"]),
    ("AMD Radeon RX 9080", ALL_CHIPS),
])
def test_windows_amd_card_name_decides_the_kernel_packages(monkeypatch, cfg, name, chips):
    _windows_amd(monkeypatch, [name])
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "rocm_win"
    assert det.device_chips == chips
    extras = ",".join(f"device-{c}" for c in chips)
    assert det.torch_packages[0] == f"torch[{extras}]==2.12.0+rocm7.14.0"


@pytest.mark.parametrize("name", ["AMD Radeon(TM) Graphics", "AMD Radeon 780M Graphics", "AMD Radeon(TM) 890M Graphics"])
def test_windows_integrated_graphics_alone_stay_off_rocm(monkeypatch, cfg, name):
    _windows_amd(monkeypatch, [name])
    assert gpu_detect.detect_backend(cfg).backend == "dml"


def test_windows_integrated_graphics_listed_first_do_not_hide_the_card(monkeypatch, cfg):
    _windows_amd(monkeypatch, ["AMD Radeon(TM) Graphics", "AMD Radeon RX 9070 XT"])
    det = gpu_detect.detect_backend(cfg)
    assert (det.gpu_name, det.device_chips) == ("AMD Radeon RX 9070 XT", ["gfx1201"])


def test_configured_chip_beats_the_name(monkeypatch, cfg):
    _windows_amd(monkeypatch, ["AMD Radeon RX 9070 XT"])
    cfg.rocm_windows = dict(cfg.rocm_windows, device="gfx1200")
    assert gpu_detect.detect_backend(cfg).device_chips == ["gfx1200"]


BROKEN_ROCM_WINDOWS = [
    ({"index_url": ""}, "config.rocm_windows_incomplete", "index_url"),
    ({"torch_version": ""}, "config.rocm_windows_incomplete", "torch_version"),
    ({"torchaudio_version": ""}, "config.rocm_windows_incomplete", "torchaudio_version"),
    ({"torchvision_version": ""}, "config.rocm_windows_incomplete", "torchvision_version"),
    ({"device": "gfx1202"}, "config.rocm_windows_device", "gfx1202"),
]


@pytest.mark.parametrize("change, key, part", BROKEN_ROCM_WINDOWS)
@pytest.mark.parametrize("forced", [True, False])
def test_broken_rocm_windows_settings_are_refused(monkeypatch, cfg, change, key, part, forced):
    _windows_amd(monkeypatch, ["AMD Radeon RX 7900 XT"])
    cfg.rocm_windows = dict(cfg.rocm_windows, **change)
    cfg.gpu_backend = "rocm_win" if forced else "auto"
    with pytest.raises(ValueError) as err:
        gpu_detect.detect_backend(cfg)
    assert err.value.args[0].key == key
    assert part in str(err.value)


@pytest.mark.parametrize("change, key, part", BROKEN_ROCM_WINDOWS)
def test_broken_rocm_windows_settings_matter_to_nobody_else(monkeypatch, cfg, change, key, part):
    cfg.rocm_windows = dict(cfg.rocm_windows, **change)
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: ["12.0"] if field == "compute_cap" else ["8192"])
    assert gpu_detect.detect_backend(cfg).backend == "cuda"
    _windows_amd(monkeypatch, [])
    monkeypatch.setattr(gpu_detect.procutil, "IS_WINDOWS", False)
    assert gpu_detect.detect_backend(cfg).backend == "rocm"


def test_torch_index_override_replaces_amds_index(monkeypatch, cfg):
    _windows_amd(monkeypatch, ["AMD Radeon RX 9070 XT"])
    cfg.torch_index_override = "https://mirror.invalid/amd"
    assert gpu_detect.detect_backend(cfg).torch_index_url == "https://mirror.invalid/amd"


def test_windows_amd_rdna4_also_matches(monkeypatch, cfg):
    _windows_amd(monkeypatch, ["AMD Radeon RX 9070 XT"])
    assert gpu_detect.detect_backend(cfg).backend == "rocm_win"


def test_windows_amd_unsupported_card_keeps_directml(monkeypatch, cfg):
    # An RX 6800 is not on AMD's Windows-ROCm list — installing a multi-GB ROCm
    # stack for it would fail at inference instead of at install.
    _windows_amd(monkeypatch, ["AMD Radeon RX 6800 XT"])
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "dml"
    assert det.extra_packages == ["torch-directml"]


def test_linux_amd_is_unaffected_by_the_windows_path(monkeypatch, cfg):
    monkeypatch.setattr(gpu_detect, "_nvidia_query", lambda field: [])
    monkeypatch.setattr(gpu_detect.procutil, "IS_WINDOWS", False)
    monkeypatch.setattr(gpu_detect, "_has_amd_gpu", lambda: True)
    det = gpu_detect.detect_backend(cfg)
    assert det.backend == "rocm"
    assert det.torch_packages == []


@pytest.mark.parametrize("names, gpu_name, chips", [
    (["NVIDIA GeForce RTX 5090"], "", ALL_CHIPS),
    ([], "", ALL_CHIPS),
    (["AMD Radeon RX 9060 XT"], "AMD Radeon RX 9060 XT", ["gfx1200"]),
])
def test_forced_rocm_win_reads_only_the_adapter_names(monkeypatch, cfg, names, gpu_name, chips):
    _probes_explode(monkeypatch)
    monkeypatch.setattr(gpu_detect, "_gpu_names", lambda: names)
    cfg.gpu_backend = "rocm_win"
    det = gpu_detect.detect_backend(cfg)
    assert (det.backend, det.python_version) == ("rocm_win", "3.12")
    assert (det.gpu_name, det.device_chips) == (gpu_name, chips)


# ------------------------------------------------------- worker pool default
def test_default_is_a_single_worker_even_on_a_big_gpu(monkeypatch):
    # A request is served by exactly one worker, so extra workers only buy
    # concurrency — the default must not silently spend VRAM on it.
    cfg = Config()  # untouched defaults
    assert cfg.max_workers == 1
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["12.0"] if field == "compute_cap" else ["32768"],  # 32 GB free
    )
    assert gpu_detect.detect_backend(cfg).max_workers_hint == 1


def test_raising_max_workers_lets_vram_decide(monkeypatch):
    cfg = Config(max_workers=8, vram_reserve_gb=1.5, per_job_gb=3.0)
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["12.0"] if field == "compute_cap" else ["16384"],  # 16 GB free
    )
    # floor((16 - 1.5) / 3) = 4, below the ceiling of 8.
    assert gpu_detect.detect_backend(cfg).max_workers_hint == 4


def test_null_max_workers_restores_auto(monkeypatch):
    cfg = Config(max_workers=None, vram_reserve_gb=1.5, per_job_gb=3.0)
    monkeypatch.setattr(
        gpu_detect,
        "_nvidia_query",
        lambda field: ["12.0"] if field == "compute_cap" else ["32768"],
    )
    # Auto is still capped at 4, not at the VRAM-derived 10.
    assert gpu_detect.detect_backend(cfg).max_workers_hint == 4
