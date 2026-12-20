# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Hardware detection and machine fingerprint.

Scans the CPU, the memory and the GPUs of the machine, and makes a
fingerprint: a hash of the operating system, the machine identifier, the CPU,
the core count, the memory and the GPU name. Ventorum checks that a
stored tuning profile belongs to this machine. The raw machine identifier and
the computer name are not stored anywhere; only the hash is.

Ported from the original Ventorum hardware detector (ventorum.legacy.hardware).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class HardwareInfo:
    """Immutable snapshot of the local machine's hardware capabilities."""

    # OS / Platform
    system: str
    release: str
    machine: str
    node_name: str

    # CPU
    cpu_processor: str
    logical_cores: int
    physical_cores: int

    # RAM
    total_ram_gb: float

    # GPU
    gpu_available: bool
    gpu_name: str | None
    gpu_count: int
    gpu_vram_gb: float | None
    cuda_version: str | None
    cuda_compute_capability: tuple[int, int] | None

    # Cryptographic Hardware Fingerprint
    machine_guid: str
    fingerprint: str

    # GPU vendor and the ROCm data (last, with defaults, so that older code
    # that makes the class without them keeps working)
    gpu_vendor: str | None = None
    hip_version: str | None = None
    gpu_arch: str | None = None

    def public_dict(self) -> dict[str, Any]:
        """Return the hardware data without the machine identifier, the computer name and the fingerprint."""
        d = self.to_dict()
        d.pop("machine_guid", None)
        d.pop("node_name", None)
        d.pop("fingerprint", None)
        return d

    def to_dict(self) -> dict[str, Any]:
        """Convert hardware info to a JSON-serializable dictionary."""
        d = asdict(self)
        if self.cuda_compute_capability is not None:
            d["cuda_compute_capability"] = list(self.cuda_compute_capability)
        return d


def _get_windows_machine_guid() -> str:
    """Retrieve the Windows MachineGuid from the registry."""
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography"
        ) as key:
            val, _ = winreg.QueryValueEx(key, "MachineGuid")
            return str(val).strip()
    except Exception:
        return ""


def _get_linux_machine_id() -> str:
    """Retrieve Linux machine-id from /etc/machine-id or /var/lib/dbus/machine-id."""
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        return content
        except Exception:
            continue
    return ""


def _get_macos_uuid() -> str:
    """Retrieve macOS IOPlatformUUID via ioreg."""
    try:
        out = subprocess.check_output(
            ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        for line in out.splitlines():
            if "IOPlatformUUID" in line:
                parts = line.split("=")
                if len(parts) >= 2:
                    return parts[1].strip().strip('"')
    except Exception:
        pass
    return ""


def _get_system_machine_id() -> str:
    """Cross-platform unique persistent machine identifier."""
    sys_name = platform.system().lower()
    if sys_name == "windows":
        guid = _get_windows_machine_guid()
        if guid:
            return f"win:{guid}"
    elif sys_name == "linux":
        mid = _get_linux_machine_id()
        if mid:
            return f"linux:{mid}"
    elif sys_name == "darwin":
        muid = _get_macos_uuid()
        if muid:
            return f"darwin:{muid}"

    # Stable fallback: combination of MAC node and node name
    node_mac = hex(uuid.getnode())
    return f"fallback:{platform.node()}:{node_mac}"


class _MemoryStatus(ctypes.Structure):
    """Windows MEMORYSTATUSEX. All memory sizes are in bytes."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _windows_memory_status() -> _MemoryStatus | None:
    """Read the current Windows memory limits."""
    stat = _MemoryStatus()
    stat.dwLength = ctypes.sizeof(stat)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat
    except (AttributeError, OSError):
        pass
    return None


def _available_memory_bytes() -> int | None:
    """Return the available host memory [bytes], or None if unknown.

    Windows gives the smaller of the available RAM and the remaining commit.
    Linux gives ``MemAvailable`` of ``/proc/meminfo``. Other systems, and
    Linux without that line, use the free pages of ``os.sysconf`` when the
    system has them. macOS has no such reading, so it gives None.
    """
    system = platform.system()
    if system == "Windows":
        stat = _windows_memory_status()
        if stat is not None:
            # Windows limits new allocations by the remaining commit charge.
            return min(stat.ullAvailPhys, stat.ullAvailPageFile)
        return None
    if system == "Darwin":
        # macOS has no available-memory reading here: os.sysconf gives only
        # the free pages, and macOS counts most memory as cache. The caps
        # then keep their defaults.
        return None
    if system == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    return _sysconf_free_bytes()


def _sysconf_free_bytes() -> int | None:
    """Return the free physical memory of ``os.sysconf`` [bytes], or None."""
    names = getattr(os, "sysconf_names", {})
    if "SC_AVPHYS_PAGES" not in names or "SC_PAGE_SIZE" not in names:
        return None
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return None
    return pages * size if pages >= 0 and size > 0 else None


def _get_total_ram_gb() -> float:
    """Cross-platform physical RAM detection in gigabytes without external dependencies."""
    sys_name = platform.system().lower()
    if sys_name == "windows":
        stat = _windows_memory_status()
        if stat is not None:
            return round(stat.ullTotalPhys / (1024**3), 2)

    elif sys_name == "linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return round(kb / (1024**2), 2)
        except Exception:
            pass

    elif sys_name == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            bytes_val = float(out.strip())
            return round(bytes_val / (1024**3), 2)
        except Exception:
            pass

    return 8.0  # conservative baseline fallback


def _get_physical_cpu_cores(logical_cores: int) -> int:
    """Estimate or query physical CPU core count."""
    sys_name = platform.system().lower()
    if sys_name == "windows":
        try:
            cmd = "Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum | Select-Object -ExpandProperty Sum"
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", cmd],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            val = int(out.strip())
            if val > 0:
                return val
        except Exception:
            pass
    elif sys_name == "linux":
        try:
            cores = set()
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                physical_id = "0"
                for line in f:
                    if line.startswith("physical id"):
                        physical_id = line.split(":")[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":")[1].strip()
                        cores.add(f"{physical_id}:{core_id}")
            if cores:
                return len(cores)
        except Exception:
            pass
    elif sys_name == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            val = int(out.strip())
            if val > 0:
                return val
        except Exception:
            pass

    # Standard heuristic if hardware queries fail: logical // 2 if hyperthreaded, else logical
    if logical_cores >= 4:
        return max(1, logical_cores // 2)
    return max(1, logical_cores)


def _nvidia_smi_gpu_info() -> dict[str, Any] | None:
    """Return the GPU data that nvidia-smi gives, or None.

    The query is a black-box call of nvidia-smi: its output gives the name,
    the memory and the count of the GPUs. It needs no PyTorch import, which
    is slow.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        lines = out.strip().splitlines()
        if not lines:
            return None
        parts = lines[0].split(",")
        mem_mb = float(parts[1].strip()) if len(parts) > 1 and parts[1].strip() else 0.0
    except Exception:
        return None
    return {
        "available": True,
        "vendor": "nvidia",
        "name": parts[0].strip(),
        "count": len(lines),
        "vram_gb": round(mem_mb / 1024.0, 2),
    }


def _detect_gpu_capabilities(load_torch: bool = True) -> dict[str, Any]:
    """Detect a GPU that PyTorch can use (NVIDIA CUDA, AMD ROCm or Apple MPS) and its specifications.

    With ROCm, PyTorch shows the AMD GPU through ``torch.cuda``: then
    ``"vendor"`` is ``"amd"``, ``"hip_version"`` is ``torch.version.hip``,
    ``"arch"`` is the gfx architecture (for example ``"gfx1101"``) and
    ``"cuda_version"`` is None. ``"compute_capability"`` is the value that
    PyTorch gives for the device.

    Parameters
    ----------
    load_torch : bool, optional
        If True (default), PyTorch gives the CUDA version, the compute
        capability and the ROCm or MPS data. If False, the name from
        nvidia-smi is enough when it finds a GPU: the machine fingerprint
        needs the name only and must not load PyTorch.

    nvidia-smi is asked when PyTorch is not loaded, and when PyTorch is
    loaded but gives no usable GPU (CUDA hidden, a CPU-only build or a failed
    init). It gives the GPU name that nvidia-smi sees in every import order,
    so the machine fingerprint does not depend on whether PyTorch was
    imported.
    """
    gpu_info: dict[str, Any] = {
        "available": False,
        "name": None,
        "count": 0,
        "vram_gb": None,
        "cuda_version": None,
        "compute_capability": None,
        "vendor": None,
        "hip_version": None,
        "arch": None,
    }

    asked_smi = False
    if "torch" not in sys.modules and not load_torch:
        asked_smi = True
        smi_info = _nvidia_smi_gpu_info()
        if smi_info is not None:
            gpu_info.update(smi_info)
            return gpu_info

    try:
        import torch
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if not torch.cuda.is_available() and mps is not None and mps.is_available():
            gpu_info.update(available=True, name="Apple MPS", count=1, vendor="apple")
            return gpu_info
        if torch.cuda.is_available():
            gpu_info["available"] = True
            gpu_info["count"] = torch.cuda.device_count()
            gpu_info["name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            hip = getattr(torch.version, "hip", None)
            if hip is not None:
                gpu_info.update(vendor="amd", hip_version=str(hip), arch=getattr(props, "gcnArchName", None))
            else:
                gpu_info.update(vendor="nvidia", cuda_version=str(torch.version.cuda))
            cap = torch.cuda.get_device_capability(0)
            gpu_info["compute_capability"] = (int(cap[0]), int(cap[1]))
            return gpu_info
    except Exception:
        pass

    # PyTorch gave no usable GPU (it returns above when CUDA or MPS works) or
    # it is not installed: nvidia-smi can still see the GPU. Ask it, so the
    # scan and the fingerprint give the same GPU in every import order.
    if not asked_smi:
        smi_info = _nvidia_smi_gpu_info()
        if smi_info is not None:
            gpu_info.update(smi_info)
    return gpu_info


def generate_fingerprint(
    system: str,
    machine_id: str,
    cpu_processor: str,
    logical_cores: int,
    total_ram_gb: float,
    gpu_name: str | None = None,
) -> str:
    """Generate a canonical SHA-256 fingerprint from hardware attributes.

    Parameters
    ----------
    system : str
        Operating system ('Windows', 'Linux', 'Darwin').
    machine_id : str
        System hardware identifier (MachineGuid, machine-id, etc.).
    cpu_processor : str
        CPU processor identifier string.
    logical_cores : int
        Number of logical CPU threads.
    total_ram_gb : float
        Total system RAM. Bucketed to nearest whole GB to prevent false
        mismatches from dynamic OS memory reservations.
    gpu_name : str or None, optional
        Name of the detected GPU, or None if no GPU was found.

    Returns
    -------
    str
        Deterministic 32-character hexadecimal fingerprint.
    """
    # Round RAM to nearest whole GB for stability
    ram_bucket = round(total_ram_gb)
    canonical = {
        "system": system.strip().lower(),
        "machine_id": machine_id.strip(),
        "cpu_processor": cpu_processor.strip(),
        "logical_cores": int(logical_cores),
        "ram_gb": int(ram_bucket),
        # The previous "gpu" field was always "none". Change the key so a
        # CPU-only machine also discards the old sweep-based batch plan.
        "gpu_name": gpu_name.strip().lower() if gpu_name else None,
    }
    raw_str = json.dumps(canonical, sort_keys=True)
    return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:32]


def scan_hardware(detect_gpu: bool = True) -> HardwareInfo:
    """Scan the machine and return a :class:`HardwareInfo`.

    With ``detect_gpu=False`` the GPU fields are empty. The fingerprint
    then describes a machine without a GPU. Use the full scan for tuning.
    """
    sys_name = platform.system()
    sys_release = platform.release()
    sys_machine = platform.machine()
    node_name = platform.node()

    cpu_proc = platform.processor() or "Unknown CPU"
    log_cores = os.cpu_count() or 1
    phys_cores = _get_physical_cpu_cores(log_cores)

    ram_gb = _get_total_ram_gb()
    gpu_data = _detect_gpu_capabilities() if detect_gpu else {
        "available": False, "name": None, "count": 0, "vram_gb": None,
        "cuda_version": None, "compute_capability": None, "vendor": None, "hip_version": None, "arch": None,
    }

    raw_machine_id = _get_system_machine_id()
    fingerprint = generate_fingerprint(
        system=sys_name,
        machine_id=raw_machine_id,
        cpu_processor=cpu_proc,
        logical_cores=log_cores,
        total_ram_gb=ram_gb,
        gpu_name=gpu_data["name"],
    )

    return HardwareInfo(
        system=sys_name,
        release=sys_release,
        machine=sys_machine,
        node_name=node_name,
        cpu_processor=cpu_proc,
        logical_cores=log_cores,
        physical_cores=phys_cores,
        total_ram_gb=ram_gb,
        gpu_available=gpu_data["available"],
        gpu_name=gpu_data["name"],
        gpu_count=gpu_data["count"],
        gpu_vram_gb=gpu_data["vram_gb"],
        cuda_version=gpu_data["cuda_version"],
        cuda_compute_capability=gpu_data["compute_capability"],
        machine_guid=raw_machine_id,
        fingerprint=fingerprint,
        gpu_vendor=gpu_data.get("vendor"),
        hip_version=gpu_data.get("hip_version"),
        gpu_arch=gpu_data.get("arch"),
    )


def get_machine_fingerprint() -> str:
    """Return the current fingerprint with the same GPU name as a full scan.

    The GPU name comes from nvidia-smi when PyTorch is not loaded (and when
    it is loaded without a usable GPU), so this path does not load PyTorch.
    """
    # Physical cores and the other display fields do not enter the hash.
    # Do not query them here: the Windows core query starts PowerShell.
    sys_name = platform.system()
    cpu_proc = platform.processor() or "Unknown CPU"
    log_cores = os.cpu_count() or 1
    ram_gb = _get_total_ram_gb()
    raw_machine_id = _get_system_machine_id()
    return generate_fingerprint(
        system=sys_name,
        machine_id=raw_machine_id,
        cpu_processor=cpu_proc,
        logical_cores=log_cores,
        total_ram_gb=ram_gb,
        gpu_name=_detect_gpu_capabilities(load_torch=False)["name"],
    )
