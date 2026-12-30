"""Synthetic hardware profiles.

Two uses: `revo plan --for mac-m3-18` lets anyone see what revo would do on a
machine they do not own, and the test matrix uses them to prove the planner
degrades sensibly from a Raspberry Pi to an 8xH100 node.
"""
from __future__ import annotations

from .hw import HW, GPU, CUDA, METAL, VULKAN, SYCL, ROCM, CPU


def _mk(name: str, **kw) -> HW:
    hw = HW(os=kw.pop("os", "Linux"), arch=kw.pop("arch", "x86_64"),
            cpu=kw.pop("cpu", name))
    for k, v in kw.items():
        setattr(hw, k, v)
    if not hw.ram_available_mb:
        hw.ram_available_mb = int(hw.ram_mb * 0.82)
    if not hw.physical_cores:
        hw.physical_cores = 8
    hw.logical_cores = hw.logical_cores or hw.physical_cores * 2
    hw.perf_cores = hw.perf_cores or hw.physical_cores
    # Apply the same rule live detection uses: a GPU too weak to offload to
    # does not get a GPU build. Without this a profile could claim Vulkan for
    # the very hardware on which revo now picks the CPU build, and the test
    # suite would be asserting against a machine that does not exist.
    # Kept as an explicit demotion rather than a call into _detect_backends,
    # because that inspects the host (nvidia-smi, vulkan-1.dll) and a profile
    # has to describe its own machine identically everywhere.
    g = hw.gpu
    if hw.backend != CPU and g is not None and g.compute_class == "weak":
        hw.backends_available = [CPU, hw.backend]
        hw.backend = CPU
    else:
        hw.backends_available = [hw.backend, CPU] if hw.backend != CPU else [CPU]
    return hw


def _apple(name: str, ram_gb: int, bw: float, cores: int, pcores: int) -> HW:
    hw = _mk(name, os="Darwin", arch="arm64", cpu=f"Apple {name}",
             ram_mb=ram_gb * 1024, bandwidth_gbs=bw, physical_cores=cores,
             logical_cores=cores, perf_cores=pcores, backend=METAL,
             apple_silicon=True, nvme=True, disk_free_gb=400,
             ram_type="LPDDR5", gpus=[GPU(f"Apple {name} GPU", vendor="apple",
                                          integrated=True)])
    return hw


PROFILES: dict[str, HW] = {
    # ---- Apple Silicon -------------------------------------------------
    "mac-m1-8":      _apple("M1", 8, 68.25, 8, 4),
    "mac-m1-16":     _apple("M1", 16, 68.25, 8, 4),
    "mac-m2-24":     _apple("M2", 24, 100.0, 8, 4),
    "mac-m3-18":     _apple("M3", 18, 102.4, 8, 4),
    "mac-m4-16":     _apple("M4", 16, 120.0, 10, 4),
    "mac-m4-pro-24": _apple("M4 Pro", 24, 273.0, 12, 8),
    "mac-m4-32":     _apple("M4", 32, 120.0, 10, 4),
    "mac-m2-pro-32": _apple("M2 Pro", 32, 200.0, 12, 8),
    "mac-m1-max-32": _apple("M1 Max", 32, 400.0, 10, 8),
    "mac-m4-max-64": _apple("M4 Max", 64, 546.0, 16, 12),
    "mac-m2-ultra-192": _apple("M2 Ultra", 192, 800.0, 24, 16),

    # ---- Windows / Linux laptops with integrated graphics --------------
    "laptop-igpu-8": _mk("Intel i5-1135G7", os="Windows", ram_mb=8192,
                         bandwidth_gbs=51.2, ram_type="LPDDR4X", ram_channels=4,
                         physical_cores=4, logical_cores=8, perf_cores=4,
                         backend=VULKAN, nvme=True, disk_free_gb=120,
                         gpus=[GPU("Intel Iris Xe", 2048, "intel", True)]),
    "laptop-igpu-16": _mk("Intel i5-12450H", os="Windows", ram_mb=16064,
                          bandwidth_gbs=68.3, ram_type="LPDDR4X", ram_channels=4,
                          physical_cores=8, logical_cores=12, perf_cores=4,
                          backend=VULKAN, nvme=True, disk_free_gb=150,
                          gpus=[GPU("Intel UHD Graphics", 2047, "intel", True)]),
    "laptop-igpu-32": _mk("AMD Ryzen 7 7840U", os="Windows", ram_mb=32768,
                          bandwidth_gbs=89.6, ram_type="LPDDR5", ram_channels=4,
                          physical_cores=8, logical_cores=16, perf_cores=8,
                          backend=VULKAN, nvme=True, disk_free_gb=400,
                          gpus=[GPU("AMD Radeon 780M", 4096, "amd", True)]),
    "strix-halo-128": _mk("AMD Ryzen AI Max+ 395", os="Windows", ram_mb=131072,
                          bandwidth_gbs=256.0, ram_type="LPDDR5X", ram_channels=8,
                          physical_cores=16, logical_cores=32, perf_cores=16,
                          backend=VULKAN, nvme=True, disk_free_gb=1800,
                          gpus=[GPU("Radeon 8060S", 98304, "amd", True)]),

    # ---- discrete NVIDIA ----------------------------------------------
    "rtx3060-12-ram32": _mk("Ryzen 5 5600", ram_mb=32768, bandwidth_gbs=51.2,
                            ram_type="DDR4", ram_channels=2, physical_cores=6,
                            backend=CUDA, nvme=True, disk_free_gb=900,
                            gpus=[GPU("RTX 3060", 12288, "nvidia")]),
    "rtx4070-12-ram32": _mk("i7-13700K", ram_mb=32768, bandwidth_gbs=83.2,
                            ram_type="DDR5", ram_channels=2, physical_cores=16,
                            perf_cores=8, backend=CUDA, nvme=True, disk_free_gb=1200,
                            gpus=[GPU("RTX 4070", 12288, "nvidia")]),
    "rtx4090-24-ram64": _mk("i9-13900K", ram_mb=65536, bandwidth_gbs=89.6,
                            ram_type="DDR5", ram_channels=2, physical_cores=24,
                            perf_cores=8, backend=CUDA, nvme=True, disk_free_gb=2000,
                            gpus=[GPU("RTX 4090", 24576, "nvidia")]),
    "rtx5090-32-ram128": _mk("Ryzen 9 9950X", ram_mb=131072, bandwidth_gbs=89.6,
                             ram_type="DDR5", ram_channels=2, physical_cores=16,
                             backend=CUDA, nvme=True, disk_free_gb=4000,
                             gpus=[GPU("RTX 5090", 32768, "nvidia")]),
    "a100-80": _mk("EPYC 7763", ram_mb=524288, bandwidth_gbs=204.8,
                   ram_type="DDR4", ram_channels=8, physical_cores=64,
                   backend=CUDA, nvme=True, disk_free_gb=8000,
                   gpus=[GPU("A100 80GB", 81920, "nvidia")]),
    "h100x8": _mk("EPYC 9654", ram_mb=1572864, bandwidth_gbs=460.8,
                  ram_type="DDR5", ram_channels=12, physical_cores=96,
                  backend=CUDA, nvme=True, disk_free_gb=20000,
                  gpus=[GPU("H100 80GB", 81920, "nvidia")] * 8),

    # ---- AMD discrete / CPU-only ---------------------------------------
    "rx7900-24-ram32": _mk("Ryzen 7 7700X", ram_mb=32768, bandwidth_gbs=83.2,
                           ram_type="DDR5", ram_channels=2, physical_cores=8,
                           backend=ROCM, nvme=True, disk_free_gb=1000,
                           gpus=[GPU("Radeon RX 7900 XTX", 24576, "amd")]),
    "server-cpu-256": _mk("EPYC 9354", ram_mb=262144, bandwidth_gbs=460.8,
                          ram_type="DDR5", ram_channels=12, physical_cores=32,
                          backend=CPU, nvme=True, disk_free_gb=4000),
    "pi5-8": _mk("Cortex-A76", arch="aarch64", ram_mb=8192, bandwidth_gbs=17.1,
                 ram_type="LPDDR4X", ram_channels=2, physical_cores=4,
                 logical_cores=4, backend=CPU, nvme=False, disk_free_gb=60),
    "cheap-vps-4": _mk("Xeon E5-2680", ram_mb=4096, bandwidth_gbs=25.6,
                       ram_type="DDR4", ram_channels=2, physical_cores=2,
                       backend=CPU, nvme=True, disk_free_gb=40),
}


def get(name: str) -> HW:
    key = name.lower().strip()
    if key in PROFILES:
        return PROFILES[key]
    matches = [k for k in PROFILES if key in k]
    if len(matches) == 1:
        return PROFILES[matches[0]]
    raise KeyError(f"unknown profile {name!r}; known: {', '.join(sorted(PROFILES))}")


def names() -> list[str]:
    return sorted(PROFILES)
