"""Hardware detection and capability profiling.

Everything revo does to go fast starts here: we need to know how much memory we
can actually spend, how many *performance* cores exist, which GPU backend will
work, and roughly how much memory bandwidth we have -- because for MoE decode,
bandwidth is the only number that matters.
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# backend identifiers
# ---------------------------------------------------------------------------
CUDA = "cuda"
METAL = "metal"
VULKAN = "vulkan"
SYCL = "sycl"
ROCM = "rocm"
CPU = "cpu"

# Rough peak bandwidth (GB/s) per memory generation, used only as a fallback
# when we cannot measure. Dual-channel assumed unless channels are detected.
_BW_PER_CHANNEL = {"DDR3": 6.4, "DDR4": 12.8, "DDR5": 19.2, "LPDDR4": 12.8, "LPDDR5": 17.0}


def _run(cmd: list[str], timeout: int = 12) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except Exception:
        return ""


def _ps(script: str, timeout: int = 20) -> str:
    """Run a PowerShell snippet (Windows only)."""
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        return ""
    return _run([exe, "-NoProfile", "-NonInteractive", "-Command", script], timeout)


# Published peak memory bandwidth, GB/s. This matters enormously: a model that
# fits in VRAM decodes at GPU bandwidth (hundreds of GB/s to >1 TB/s), while one
# byte of spill drops that layer to PCIe/system-RAM speed. Planning without it
# makes a 24 GB 4090 pick a 50 GB quant and run 6x slower than necessary.
_GPU_BW = [
    (r"h100|h200", 3350.0), (r"a100.*80|a100-sxm", 2039.0), (r"a100", 1555.0),
    (r"b200|gb200", 8000.0), (r"l40|l40s", 864.0), (r"a6000", 768.0),
    (r"a40", 696.0), (r"v100", 900.0),
    (r"5090", 1792.0), (r"5080", 960.0), (r"5070 ti", 896.0), (r"5070", 672.0),
    (r"5060 ti", 448.0), (r"5060", 448.0),
    (r"4090", 1008.0), (r"4080 super", 736.0), (r"4080", 717.0),
    (r"4070 ti super", 672.0), (r"4070 ti", 504.0), (r"4070 super", 504.0),
    (r"4070", 504.0), (r"4060 ti", 288.0), (r"4060", 272.0),
    (r"3090 ti", 1008.0), (r"3090", 936.0), (r"3080 ti", 912.0), (r"3080", 760.0),
    (r"3070 ti", 608.0), (r"3070", 448.0), (r"3060 ti", 448.0), (r"3060", 360.0),
    (r"3050", 224.0),
    (r"2080 ti", 616.0), (r"2080", 448.0), (r"2070", 448.0), (r"2060", 336.0),
    (r"7900 xtx", 960.0), (r"7900 xt", 800.0), (r"7900 gre", 576.0),
    (r"7800 xt", 624.0), (r"7700 xt", 432.0), (r"7600", 288.0),
    (r"9070 xt", 644.0), (r"9070", 644.0),
    (r"6900 xt|6800 xt", 512.0), (r"6700 xt", 384.0),
    (r"mi300|mi325", 5300.0), (r"mi250", 3200.0), (r"mi210", 1638.0),
    (r"arc b580", 456.0), (r"arc a770", 560.0), (r"arc a750", 512.0),
    (r"arc a580", 512.0), (r"arc a380", 186.0),
]


@dataclass
class GPU:
    name: str = ""
    vram_mb: int = 0
    vendor: str = ""          # nvidia / amd / intel / apple
    integrated: bool = False
    bandwidth_gbs: float = 0.0
    backend_reported: bool = False

    @property
    def shared_memory(self) -> bool:
        """True when GPU memory is carved out of system RAM (iGPU / Apple SoC)."""
        return self.integrated or self.vendor == "apple"

    @property
    def compute_class(self) -> str:
        """How much compute an integrated GPU actually brings.

        Measured on an i5-12450H (Intel UHD, Vulkan): offloading 18 of 28
        layers of a dense 1.7B gave 19.0 tok/s decode, while pure CPU gave
        27.9 -- the iGPU was 1.47x SLOWER. It shares the memory bus, so it adds
        no bandwidth, and a split model pays a device sync every layer. Weak
        iGPUs should therefore not take decode work at all.

        Stronger integrated parts (RDNA3 iGPUs, Arc, Apple) have enough compute
        to be worth the sync, so they are classed separately.
        """
        if not self.shared_memory:
            return "discrete"
        low = self.name.lower()
        if self.vendor == "apple":
            return "strong"
        if re.search(r"8060s|8050s|radeon 8\d{3}|890m|880m|780m|760m|"
                     r"arc.*graphics|arc [ab]\d|xe2", low):
            return "strong"
        if re.search(r"iris xe|iris plus|vega \d|radeon graphics|680m|660m",
                     low):
            return "medium"
        if re.search(r"uhd graphics|hd graphics|uhd$", low):
            return "weak"
        return "medium"

    def bandwidth(self, system_bw: float) -> float:
        """Effective memory bandwidth for weights living in this GPU's memory."""
        if self.shared_memory:
            # An iGPU reads the same DIMMs as the CPU over the same bus. Its
            # only edge is parallel compute, not bandwidth.
            return system_bw
        if self.bandwidth_gbs:
            return self.bandwidth_gbs
        low = self.name.lower()
        for pat, bw in _GPU_BW:
            if re.search(pat, low):
                return bw
        # unknown discrete card: assume a modest GDDR6 x128 config
        return 320.0


@dataclass
class HW:
    os: str = ""
    arch: str = ""
    cpu: str = ""
    physical_cores: int = 0
    logical_cores: int = 0
    perf_cores: int = 0        # P-cores on hybrid Intel; == physical elsewhere
    ram_mb: int = 0
    ram_available_mb: int = 0
    ram_type: str = ""
    ram_speed_mts: int = 0
    ram_channels: int = 0
    ram_data_width: int = 0
    bandwidth_gbs: float = 0.0        # best available: measured if we have it
    bandwidth_measured: float = 0.0   # from the memcpy microbenchmark
    gpus: list[GPU] = field(default_factory=list)
    backend: str = CPU
    backends_available: list[str] = field(default_factory=list)
    apple_silicon: bool = False
    disk_free_gb: float = 0.0
    nvme: bool = False

    # -- derived -----------------------------------------------------------
    @property
    def gpu(self) -> Optional[GPU]:
        return self.gpus[0] if self.gpus else None

    @property
    def unified_memory(self) -> bool:
        return self.apple_silicon or (bool(self.gpu) and self.gpu.shared_memory)

    @property
    def vram_mb(self) -> int:
        """Addressable GPU memory, summed over usable GPUs of one vendor."""
        if self.apple_silicon:
            # Metal's default working-set limit is ~75% of unified memory
            # (raisable via iogpu.wired_limit_mb, which `revo doctor` suggests).
            return int(self.ram_mb * 0.75)
        return sum(g.vram_mb for g in self.compute_gpus)

    @property
    def compute_gpus(self) -> list[GPU]:
        """GPUs a model could actually be split across.

        Mixing vendors is not supported by a single compute backend, so we
        keep the best vendor's cards only.
        """
        if not self.gpus:
            return []
        disc = [g for g in self.gpus if not g.integrated and g.vram_mb > 512]
        pool = disc or self.gpus[:1]
        vendor = pool[0].vendor
        return [g for g in pool if g.vendor == vendor]

    @property
    def n_gpus(self) -> int:
        return len(self.compute_gpus)

    def gpu_bandwidth(self) -> float:
        gs = self.compute_gpus
        if not gs:
            return self.bandwidth_gbs
        if self.apple_silicon:
            return self.bandwidth_gbs
        # Tensor-parallel split across identical cards adds bandwidth, but
        # interconnect sync eats some of it.
        bw = gs[0].bandwidth(self.bandwidth_gbs)
        if len(gs) > 1:
            bw *= len(gs) * 0.85
        return bw

    def budget_mb(self, headroom_mb: int = 2600) -> int:
        """How much memory a model is allowed to occupy (weights + KV + ctx)."""
        base = max(self.ram_available_mb, int(self.ram_mb * 0.80))
        return max(1024, min(base, self.ram_mb - headroom_mb))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["unified_memory"] = self.unified_memory
        d["vram_mb"] = self.vram_mb
        d["budget_mb"] = self.budget_mb()
        return d


# ---------------------------------------------------------------------------
# per-platform probes
# ---------------------------------------------------------------------------
def on_battery() -> Optional[bool]:
    """True when running on battery, False on mains, None if unknown.

    It matters more than any setting: on battery most laptops hold the CPU
    to a fraction of its speed, and a model runs several times slower.
    """
    try:
        import psutil  # type: ignore
        b = psutil.sensors_battery()
        if b is not None and b.power_plugged is not None:
            return not b.power_plugged
        if b is None:
            return False                      # no battery: a desktop
    except Exception:
        pass
    try:
        if sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte),
                            ("pct", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                            ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
            st = _Status()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
                return {0: True, 1: False}.get(st.ac)
        elif sys.platform == "darwin":
            out = _run(["pmset", "-g", "batt"], timeout=5)
            if "Battery Power" in out:
                return True
            if "AC Power" in out:
                return False
        else:
            for f in Path("/sys/class/power_supply").glob("*/online"):
                if "BAT" not in f.parent.name.upper():
                    return f.read_text().strip() == "0"
    except Exception:
        pass
    return None


def _cpu_counts() -> tuple[int, int, int]:
    """(physical, logical, perf_cores)"""
    logical = os.cpu_count() or 4
    physical = logical
    perf = logical
    try:
        import psutil  # type: ignore
        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        pass

    if sys.platform == "darwin":
        p = _run(["sysctl", "-n", "hw.perflevel0.physicalcpu"]).strip()
        if p.isdigit():
            perf = int(p)
        else:
            perf = physical
    elif sys.platform == "linux":
        # Intel hybrid: E-cores have smaller max freq / cpu_capacity.
        caps: dict[int, int] = {}
        for c in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
            f = c / "cpu_capacity"
            if f.exists():
                try:
                    caps[int(c.name[3:])] = int(f.read_text().strip())
                except Exception:
                    pass
        if caps:
            mx = max(caps.values())
            perf = sum(1 for v in caps.values() if v >= mx * 0.9) or physical
        else:
            perf = physical
    elif sys.platform == "win32":
        # Hybrid detection: count distinct max-frequency classes is unreliable
        # via WMI, so approximate from the known "12th Gen+ i5/i7/i9 H/P/U" split
        # using physical vs logical: P-cores are SMT (2 threads), E-cores are not.
        # logical = 2*P + E, physical = P + E  ->  P = logical - physical
        p = logical - physical
        perf = p if 0 < p < physical else physical
    else:
        perf = physical
    return physical, logical, max(1, perf)


def _mem_windows(hw: HW) -> None:
    out = _ps(
        "$m=Get-CimInstance Win32_PhysicalMemory;"
        "$t=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
        "$o=Get-CimInstance Win32_OperatingSystem;"
        "$f=$m|Select-Object -First 1;"
        "$obj=[ordered]@{total=$t;free=$o.FreePhysicalMemory*1024;"
        "speed=($m|Measure-Object -Property Speed -Maximum).Maximum;"
        "sticks=@($m).Count;"
        "channels=(@($m|ForEach-Object{($_.DeviceLocator -replace '-DIMM.*','')}|Sort-Object -Unique)).Count;"
        "smbios=[int]$f.SMBIOSMemoryType;width=[int]$f.DataWidth;"
        "ff=[int]$f.FormFactor};"
        "$obj|ConvertTo-Json -Compress"
    )
    try:
        d = json.loads(out.strip().splitlines()[-1])
        hw.ram_mb = int(int(d["total"]) / 1048576)
        hw.ram_available_mb = int(int(d["free"]) / 1048576)
        hw.ram_speed_mts = int(d.get("speed") or 0)
        hw.ram_channels = int(d.get("channels") or 0) or int(d.get("sticks") or 0)
        hw.ram_data_width = int(d.get("width") or 0)
        types = {20: "DDR", 21: "DDR2", 24: "DDR3", 26: "DDR4", 34: "DDR5",
                 35: "LPDDR4", 36: "LPDDR5", 37: "LPDDR5"}
        hw.ram_type = types.get(int(d.get("smbios") or 0), "")
        if not hw.ram_type:
            # SMBIOS type is often unset/unknown on soldered laptop memory.
            # Infer: >=4 channels of small soldered modules == LPDDR.
            sticks = int(d.get("sticks") or 0)
            soldered = int(d.get("ff") or 0) in (13, 0)  # 13 = row of chips
            if sticks >= 4 and (soldered or hw.ram_channels >= 4):
                hw.ram_type = "LPDDR5" if hw.ram_speed_mts >= 5000 else "LPDDR4X"
            else:
                hw.ram_type = "DDR5" if hw.ram_speed_mts >= 4000 else "DDR4"
    except Exception:
        pass


def _mem_darwin(hw: HW) -> None:
    t = _run(["sysctl", "-n", "hw.memsize"]).strip()
    if t.isdigit():
        hw.ram_mb = int(int(t) / 1048576)
    vm = _run(["vm_stat"])
    m = re.search(r"Pages free:\s+(\d+)", vm)
    m2 = re.search(r"Pages inactive:\s+(\d+)", vm)
    if m:
        pages = int(m.group(1)) + (int(m2.group(1)) if m2 else 0)
        hw.ram_available_mb = int(pages * 16384 / 1048576)
    hw.ram_type = "LPDDR5" if hw.apple_silicon else "LPDDR4"


def _mem_linux(hw: HW) -> None:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k.strip()] = int(v.strip().split()[0])
        hw.ram_mb = info.get("MemTotal", 0) // 1024
        hw.ram_available_mb = info.get("MemAvailable", 0) // 1024
    except Exception:
        pass
    out = _run(["dmidecode", "-t", "memory"])  # usually needs root; best effort
    m = re.search(r"Speed:\s+(\d+)\s*MT/s", out)
    if m:
        hw.ram_speed_mts = int(m.group(1))
    m = re.search(r"Type:\s+(LPDDR\d|DDR\d)", out)
    if m:
        hw.ram_type = m.group(1).upper()


def _gpus_windows() -> list[GPU]:
    out = _ps(
        "Get-CimInstance Win32_VideoController | ForEach-Object {"
        "[ordered]@{name=$_.Name;ram=$_.AdapterRAM} } | ConvertTo-Json -Compress"
    )
    gpus: list[GPU] = []
    try:
        data = json.loads(out.strip().splitlines()[-1])
        if isinstance(data, dict):
            data = [data]
    except Exception:
        data = []
    # AdapterRAM is a signed 32-bit field and wraps above 4GB; prefer the
    # DedicatedVideoMemory from the registry when we can get it.
    reg = _ps(
        "Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\"
        "{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue |"
        " ForEach-Object { [ordered]@{d=$_.'HardwareInformation.qwMemorySize'} } | ConvertTo-Json -Compress"
    )
    dedicated: list[int] = []
    try:
        rd = json.loads(reg.strip().splitlines()[-1])
        if isinstance(rd, dict):
            rd = [rd]
        dedicated = [int(x["d"]) for x in rd if x.get("d")]
    except Exception:
        pass

    for i, g in enumerate(data):
        name = str(g.get("name") or "")
        low = name.lower()
        if any(s in low for s in ("parsec", "virtual display", "meta ", "remote display",
                                  "basic render", "citrix", "idd ", "oray")):
            continue  # virtual display adapters are not compute devices
        vendor = ("nvidia" if "nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low
                  else "amd" if "amd" in low or "radeon" in low
                  else "intel" if "intel" in low else "")
        integrated = any(s in low for s in ("uhd graphics", "iris", "integrated",
                                            "vega 3", "vega 7", "vega 8", "radeon graphics",
                                            "hd graphics", "arc graphics"))
        vram = int((g.get("ram") or 0) / 1048576)
        if i < len(dedicated) and dedicated[i] > 0:
            vram = int(dedicated[i] / 1048576)
        gpus.append(GPU(name=name, vram_mb=vram, vendor=vendor, integrated=integrated))

    # discrete GPUs first
    gpus.sort(key=lambda g: (g.integrated, -g.vram_mb))
    return gpus


def _gpus_darwin() -> list[GPU]:
    name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    return [GPU(name=f"Apple {name} GPU", vendor="apple", integrated=True)]


def _gpus_linux() -> list[GPU]:
    gpus: list[GPU] = []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    for line in out.strip().splitlines():
        if "," in line:
            n, m = line.split(",", 1)
            try:
                gpus.append(GPU(name=n.strip(), vram_mb=int(float(m)), vendor="nvidia"))
            except Exception:
                pass
    if not gpus:
        out = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
        if "vram" in out.lower():
            gpus.append(GPU(name="AMD ROCm GPU", vendor="amd"))
    if not gpus:
        out = _run(["lspci"])
        for line in out.splitlines():
            if "VGA" in line or "Display" in line:
                low = line.lower()
                vendor = "intel" if "intel" in low else "amd" if "amd" in low else ""
                gpus.append(GPU(name=line.split(":")[-1].strip(), vendor=vendor,
                                integrated="intel" in low))
                break
    return gpus


def _detect_backends(hw: HW) -> list[str]:
    """Which compute backends could plausibly run here, best first.

    This describes the machine for the planner; it does not select a binary.
    The backend has to match the class of machine, not merely the presence of
    a GPU. Three cases, and they want different things:

      unified memory (Apple Silicon)   Metal: one pool, no transfers
      a GPU worth offloading to        CUDA / ROCm / Vulkan
      no such GPU                      CPU

    The last case was the broken one. Any GPU at all, however feeble, used to
    put Vulkan first -- so this laptop's Intel UHD won, although offloading to
    it measured 1.47x SLOWER than staying on the CPU. A weak iGPU now ranks
    below the CPU; the GPU backends stay listed after it.
    """
    avail: list[str] = []
    g = hw.gpu

    if hw.apple_silicon:
        return [METAL, CPU]

    # Decided before anything is appended, so it can reorder the whole list.
    weak_igpu = bool(g) and g.compute_class == "weak"

    if g and g.vendor == "nvidia":
        if shutil.which("nvidia-smi"):
            avail.append(CUDA)
    if g and g.vendor == "amd":
        if sys.platform == "linux" and shutil.which("rocm-smi"):
            avail.append(ROCM)

    # Vulkan: works on basically every modern GPU incl. Intel iGPUs.
    vulkan = False
    if sys.platform == "win32":
        vulkan = Path(r"C:\Windows\System32\vulkan-1.dll").exists()
    elif sys.platform == "linux":
        vulkan = bool(shutil.which("vulkaninfo")) or any(
            Path(p).exists() for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
                                       "/usr/lib64/libvulkan.so.1"))
    if vulkan and g:
        avail.append(VULKAN)

    # SYCL (Intel oneAPI) is often faster than Vulkan on Intel iGPUs but needs
    # the oneAPI runtime, so we only advertise it, never auto-select.
    if g and g.vendor == "intel":
        avail.append(SYCL)

    if weak_igpu:
        # Keep the GPU backends reachable, just not chosen.
        return [CPU] + avail
    avail.append(CPU)
    return avail


def _estimate_bandwidth(hw: HW) -> float:
    if hw.apple_silicon:
        # published figures by chip class
        name = hw.cpu.lower()
        for key, bw in (("m4 max", 546), ("m4 pro", 273), ("m3 max", 400), ("m3 pro", 150),
                        ("m2 ultra", 800), ("m2 max", 400), ("m2 pro", 200),
                        ("m1 ultra", 800), ("m1 max", 400), ("m1 pro", 200),
                        ("m4", 120), ("m3", 100), ("m2", 100), ("m1", 68)):
            if key in name:
                return float(bw)
        return 100.0
    if hw.ram_speed_mts and hw.ram_channels:
        # Peak = MT/s * total_bus_width_bits / 8.
        # LPDDR4x/5 expose many narrow 32-bit channels (a 4-channel LPDDR4x
        # laptop is a 128-bit bus, NOT 4x64=256-bit), while DDR4/DDR5 DIMM
        # channels are 64-bit. Getting this wrong inflates the ceiling 2-4x.
        lp = hw.ram_type.startswith("LP")
        if lp:
            # WMI reports DataWidth=64 for soldered LPDDR, which is wrong: an
            # LPDDR4x/5 "channel" as enumerated by SMBIOS is 32 bits wide, so a
            # 4-channel laptop has a 128-bit bus (~68 GB/s at 4267 MT/s).
            total_bits = min(32 * max(1, hw.ram_channels), 256)
        else:
            width = hw.ram_data_width if hw.ram_data_width in (32, 64) else 64
            total_bits = width * max(1, hw.ram_channels)
        return round(hw.ram_speed_mts * total_bits / 8 / 1000, 1)
    per = _BW_PER_CHANNEL.get(hw.ram_type, 12.8)
    return round(per * max(2, hw.ram_channels or 2), 1)


def _disk(hw: HW) -> None:
    try:
        root = Path(os.environ.get("REVO_HOME", Path.home())).anchor or "/"
        usage = shutil.disk_usage(root)
        hw.disk_free_gb = round(usage.free / 1e9, 1)
    except Exception:
        pass
    if sys.platform == "win32":
        out = _ps("(Get-PhysicalDisk | Select-Object -First 1).BusType")
        hw.nvme = "NVMe" in out
    elif sys.platform == "linux":
        hw.nvme = any(Path("/sys/block").glob("nvme*"))
    else:
        hw.nvme = True  # all Apple Silicon machines


def _bw_cache_path() -> Path:
    from .config import revo_home
    return revo_home() / "bandwidth.json"


_PROBE_VERSION = 2       # bump when the kernel changes; old results are void


def _load_measured() -> float:
    try:
        d = json.loads(_bw_cache_path().read_text())
        if int(d.get("version") or 1) != _PROBE_VERSION:
            return 0.0
        return float(d.get("read_gbs") or 0.0)
    except Exception:
        return 0.0


def measure_bandwidth(size_mb: int = 768, reps: int = 6,
                      threads: int = 0) -> float:
    """Measure real sustained *aggregate* memory read bandwidth.

    This is the single most predictive number for MoE decode speed:
        tokens/sec ~= (GB/s) / (GB of weights touched per token)
    A single-threaded reduction badly understates a multi-channel machine, so we
    fan disjoint slices out across threads (numpy drops the GIL inside .sum())
    and stream a buffer far larger than L3. Best run wins.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor
    try:
        import numpy as np
    except Exception:
        return 0.0

    nthreads = threads or max(1, (detect().physical_cores or 4))
    n = (size_mb * 1024 * 1024) // 8
    n -= n % nthreads
    a = np.ones(n, dtype=np.float64)
    chunk = n // nthreads
    slices = [(i * chunk, (i + 1) * chunk) for i in range(nthreads)]

    af = a.view(np.float32)            # f32 dot saturates far better than f64 sum
    def work(sl):
        lo, hi = sl
        v = af[lo * 2:hi * 2]
        return float(np.dot(v, v))

    best = 0.0
    with ThreadPoolExecutor(max_workers=nthreads) as ex:
        list(ex.map(work, slices))          # warm up / fault pages in
        for _ in range(reps):
            t0 = time.perf_counter()
            list(ex.map(work, slices))
            dt = time.perf_counter() - t0
            if dt > 0:
                best = max(best, (a.nbytes / dt) / 1e9)
    # NOTE: this is a *floor*, not the peak. numpy's per-call overhead means we
    # typically reach only ~30-50% of what hand-tuned AVX2/NEON kernels
    # sustain, so we never let it override the theoretical peak -- it
    # only catches gross misdetection (e.g. single-channel memory).
    try:
        p = _bw_cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"read_gbs": round(best, 1),
                                 "threads": nthreads, "size_mb": size_mb,
                                 "version": _PROBE_VERSION}))
    except Exception:
        pass
    return round(best, 1)


_CACHE: Optional[HW] = None


# Detection shells out to WMI/PowerShell on Windows, sysctl on macOS and
# dmidecode on Linux. That is seconds
# of work on an idle machine and much worse on a busy one -- and every revo
# command needs it, so every command paid for it.
#
# Worse than slow, it was fragile. Under memory pressure these probes start
# failing one at a time: the CPU name degraded to "Intel64 Family 6 Model 154"
# and the GPU probe returned nothing, so the planner concluded the machine had
# no GPU and planned a different backend entirely. A transient probe failure
# must not silently change the plan.
#
# So the stable facts are cached on disk, keyed to a fingerprint of the machine
# and version-stamped so an upgrade re-probes. Only genuinely volatile values
# -- free memory, free disk -- are re-read on each call.
_HW_CACHE_VERSION = 3
_HW_CACHE_TTL = 7 * 24 * 3600


def _hw_cache_path() -> Path:
    from .config import revo_home
    return revo_home() / "state" / "hw.json"


def _hw_fingerprint() -> dict:
    """Cheap facts that must still hold for a cached probe to be valid."""
    return {"v": _HW_CACHE_VERSION, "os": platform.system(),
            "arch": platform.machine(), "cpus": os.cpu_count() or 0}


def _hw_to_dict(hw: HW) -> dict:
    d = {k: v for k, v in asdict(hw).items() if k != "gpus"}
    d["gpus"] = [asdict(g) for g in hw.gpus]
    return d


def _hw_from_dict(d: dict) -> HW:
    raw_gpus = d.pop("gpus", []) or []
    gpu_fields = {f.name for f in dataclasses.fields(GPU)}
    gpus = [GPU(**{k: v for k, v in g.items() if k in gpu_fields})
            for g in raw_gpus]
    hw_fields = {f.name for f in dataclasses.fields(HW)}
    hw = HW(**{k: v for k, v in d.items() if k in hw_fields})
    hw.gpus = gpus
    return hw


def _save_hw(hw: HW) -> None:
    try:
        p = _hw_cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"fingerprint": _hw_fingerprint(),
                                 "saved": time.time(),
                                 "hw": _hw_to_dict(hw)}))
    except Exception:
        pass        # a cache that cannot be written is not an error


def _load_hw() -> Optional[HW]:
    try:
        d = json.loads(_hw_cache_path().read_text())
    except Exception:
        return None
    if d.get("fingerprint") != _hw_fingerprint():
        return None
    if time.time() - float(d.get("saved") or 0) > _HW_CACHE_TTL:
        return None
    try:
        hw = _hw_from_dict(dict(d["hw"]))
    except Exception:
        return None
    # A cached probe with no RAM figure came from a failed run; re-probe.
    return hw if hw.ram_mb else None


def _refresh_volatile(hw: HW) -> HW:
    try:
        import psutil  # type: ignore
        hw.ram_available_mb = int(psutil.virtual_memory().available / 1048576)
    except Exception:
        pass
    try:
        usage = shutil.disk_usage(str(Path.home()))
        hw.disk_free_gb = round(usage.free / 1e9, 1)
    except Exception:
        pass
    return hw


def detect(refresh: bool = False) -> HW:
    """Describe this machine. Cached, because probing it is slow and flaky."""
    global _CACHE
    if _CACHE is not None and not refresh:
        return _refresh_volatile(_CACHE)

    if not refresh:
        cached = _load_hw()
        if cached is not None:
            if not cached.nvme and sys.platform == "win32":
                # a probe that failed once must not mark the drive slow for good
                _disk(cached)
                if cached.nvme:
                    _save_hw(cached)
            _CACHE = _refresh_volatile(cached)
            return _CACHE

    hw = HW()
    hw.os = platform.system()
    hw.arch = platform.machine()
    hw.apple_silicon = sys.platform == "darwin" and hw.arch in ("arm64", "aarch64")
    hw.cpu = platform.processor() or hw.arch

    if sys.platform == "win32":
        hw.cpu = (_ps("(Get-CimInstance Win32_Processor).Name").strip().splitlines() or [hw.cpu])[-1]
        _mem_windows(hw)
        hw.gpus = _gpus_windows()
    elif sys.platform == "darwin":
        hw.cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or hw.cpu
        _mem_darwin(hw)
        hw.gpus = _gpus_darwin()
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    hw.cpu = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
        _mem_linux(hw)
        hw.gpus = _gpus_linux()

    hw.physical_cores, hw.logical_cores, hw.perf_cores = _cpu_counts()
    if not hw.ram_mb:
        try:
            import psutil  # type: ignore
            vm = psutil.virtual_memory()
            hw.ram_mb = int(vm.total / 1048576)
            hw.ram_available_mb = int(vm.available / 1048576)
        except Exception:
            hw.ram_mb = 8192
    if not hw.ram_available_mb:
        hw.ram_available_mb = int(hw.ram_mb * 0.7)

    hw.backends_available = _detect_backends(hw)
    hw.backend = hw.backends_available[0] if hw.backends_available else CPU
    hw.bandwidth_gbs = _estimate_bandwidth(hw)
    _disk(hw)
    cached = _load_measured()
    if cached:
        hw.bandwidth_measured = cached
        # Trust the microbenchmark only when it exceeds the theoretical peak
        # (means we misdetected channels) or when we had no estimate at all.
        if not hw.bandwidth_gbs or cached > hw.bandwidth_gbs:
            hw.bandwidth_gbs = cached
    _CACHE = hw
    _save_hw(hw)
    return hw


def summary(hw: Optional[HW] = None) -> str:
    hw = hw or detect()
    g = hw.gpu
    lines = [
        f"os         {hw.os} {hw.arch}",
        f"cpu        {hw.cpu}",
        f"cores      {hw.perf_cores}P / {hw.physical_cores} physical / {hw.logical_cores} threads",
        f"ram        {hw.ram_mb/1024:.1f} GB {hw.ram_type} {hw.ram_speed_mts or '?'} MT/s "
        f"x{hw.ram_channels or '?'}ch  ({hw.ram_available_mb/1024:.1f} GB free)",
        f"bandwidth  {hw.bandwidth_gbs:.0f} GB/s peak"
        # The numpy probe is a loose lower bound, so quoting it next to the peak
        # usually just confuses. Show it only when it contradicts the peak,
        # which is the case where it is actually telling us something.
        + (f"  (probe measured {hw.bandwidth_measured:.0f} - "
           f"peak may be misdetected)"
           if hw.bandwidth_measured > hw.bandwidth_gbs * 0.95 else "")
        + "   - decode ceiling",
        f"gpu        {g.name if g else 'none'}"
        + (f" x{hw.n_gpus}" if hw.n_gpus > 1 else "")
        + (f"  {hw.vram_mb} MB{' shared' if g and g.shared_memory else ''}"
           f"  {hw.gpu_bandwidth():.0f} GB/s" if g else ""),
        f"backend    {hw.backend}   (available: {', '.join(hw.backends_available)})",
        f"disk       {hw.disk_free_gb:.0f} GB free{' NVMe' if hw.nvme else ''}",
        f"budget     {hw.budget_mb()/1024:.1f} GB for model weights + KV cache",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())


# ---------------------------------------------------------------------------
# does it fit *right now*
# ---------------------------------------------------------------------------
def memory_hogs(limit: int = 4, min_gb: float = 0.4) -> list[tuple[str, float]]:
    """The largest things in memory, grouped by program name."""
    try:
        import psutil  # type: ignore
    except Exception:
        return []
    by_name: dict[str, float] = {}
    skip = {"memcompression", "system", "registry", "system idle process"}
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (p.info["name"] or "").strip()
            mi = p.info["memory_info"]
            if not name or mi is None or name.lower() in skip:
                continue
            by_name[name] = by_name.get(name, 0.0) + mi.rss / 1e9
        except Exception:
            continue
    rows = sorted(by_name.items(), key=lambda kv: -kv[1])
    return [(n, round(g, 1)) for n, g in rows if g >= min_gb][:limit]


def fit_now(ram_need_gb: float, hw: "HW", slack_gb: float = 0.6) -> dict:
    """Compare what a plan needs in system RAM with what is free this second.

    The planner budgets against the machine: it assumes a 16 GB laptop can
    give a model ~13 GB. That is right about the hardware and wrong about a
    Tuesday afternoon with a browser open. When the weights do not fit in
    what is actually free, the OS pages them from disk on every token -- the
    30B measured 4.4 tok/s instead of 10.8, and four minutes to its first
    word -- and nothing said why. This is the check that says why.
    """
    try:
        import psutil  # type: ignore
        free = psutil.virtual_memory().available / 1e9
    except Exception:
        free = hw.ram_available_mb / 1024
    short = ram_need_gb + slack_gb - free
    return {"need_gb": round(ram_need_gb, 1), "free_gb": round(free, 1),
            "short_gb": round(max(0.0, short), 1), "fits": short <= 0,
            "hogs": memory_hogs() if short > 0 else []}
