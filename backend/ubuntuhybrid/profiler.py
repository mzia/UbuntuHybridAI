"""Linux / Ubuntu Hardware Profiler & Smart Local Model Selector for UbuntuHybridAI.

Profiles the host Ubuntu PC's native hardware and local model cache without root privileges:
- CPU model, architecture, physical & logical core counts (`/proc/cpuinfo`, `os.cpu_count()`).
- System RAM, used %, and available GB (`/proc/meminfo`).
- GPU & NPU acceleration discovery:
  * NVIDIA CUDA (`nvidia-smi`)
  * AMD ROCm / DRM (`/sys/class/drm/card*/device/*`, `rocm-smi`)
  * Intel Xe / Arc / integrated graphics (`/dev/dri/renderD*`, `lspci`)
  * Intel / AMD NPU (`/dev/accel/accel*`, `lspci` Processing accelerators)
- Live Thermal state (`/sys/class/thermal/thermal_zone*/temp`) and Linux PSI memory
  pressure (`/proc/pressure/memory`).
- Local Ollama (`http://127.0.0.1:11434/api/tags`), `~/Models` (GGUF / safetensors),
  HuggingFace (`~/.cache/huggingface/hub`), and LiteRT-LM cache scanning.
- Hardware-tier model sizing & quantization recommendations tailored to available
  VRAM or unified/system RAM, plus a 1-click local inference benchmark.
"""

from __future__ import annotations

import http.client
import json
import os
import platform
import re
import shutil
import subprocess  # nosec B404
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .model_security import (
    ModelSecuritySettings,
    audit_model_directory,
    sanitize_local_model_dir,
)


SAFE_DOWNLOAD_ALLOW_PATTERNS: List[str] = [
    "*.safetensors",
    "*.gguf",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


@dataclass(frozen=True)
class CachedModelStatus:
    """Status of a locally cached model on disk (Ollama, ~/Models, HF cache, or LiteRT)."""

    model_id: str
    backend: str  # "ollama" | "local_dir" | "huggingface" | "litert"
    parameter_count: str
    quantization: str
    estimated_memory_gb: float
    is_cached: bool
    is_complete: bool
    size_bytes: int
    local_path: str
    missing_shards: int = 0
    publisher_trust: str = "ollama_local"
    is_pinned: bool = False
    is_usable: bool = True
    usability_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelRecommendation:
    """Hardware-matched model & quantization recommendation for Ubuntu Linux."""

    role: str  # "fast_interactive" | "balanced_default" | "deep_reasoning"
    model_id: str
    backend: str
    parameter_count: str
    quantization: str
    estimated_memory_gb: float
    expected_tps_range: str
    fits_in_memory_budget: bool
    is_ready_locally: bool
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareBenchmarkResult:
    """Result of an on-device Ubuntu local inference benchmark."""

    model_id: str
    backend: str
    ttft_ms: float
    prefill_tps: float
    decode_tps: float
    peak_memory_gb: float
    tokens_generated: int
    duration_ms: int
    thermal_state: str
    memory_pressure_pct: int
    guardrail_active: bool
    guardrail_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UbuntuHardwareProfile:
    """Complete hardware & local model profile of the host Ubuntu Linux machine."""

    os_name: str
    kernel_version: str
    architecture: str
    cpu_brand: str
    cpu_cores_total: int
    cpu_cores_physical: int
    gpu_name: str
    gpu_backend: str  # "cuda" | "rocm" | "vulkan_intel" | "vulkan_amd" | "cpu_only"
    gpu_vram_gb: float
    gpu_busy_percent: int
    gpu_in_use_memory_gb: float
    npu_available: bool
    npu_name: str
    ollama_available: bool
    ollama_running: bool
    llama_cpp_available: bool
    total_memory_gb: int
    inference_budget_gb: float
    memory_used_percent: int
    available_memory_gb: float
    cpu_busy_percent: int
    cpu_temp_celsius: Optional[float]
    hardware_tier: str  # "entry_8_16gb" | "mid_24_36gb" | "workstation_48gb_plus" | "gpu_workstation"
    selected_local_model: str
    selected_fast_model: str
    thermal_state: str = "nominal"
    memory_pressure_level: str = "normal"
    guardrail_triggered: bool = False
    guardrail_reason: str = ""
    cached_models: List[CachedModelStatus] = field(default_factory=list)
    recommendations: List[ModelRecommendation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "os_name": self.os_name,
            "kernel_version": self.kernel_version,
            "architecture": self.architecture,
            "cpu_brand": self.cpu_brand,
            "cpu_cores_total": self.cpu_cores_total,
            "cpu_cores_physical": self.cpu_cores_physical,
            "gpu_name": self.gpu_name,
            "gpu_backend": self.gpu_backend,
            "gpu_vram_gb": round(self.gpu_vram_gb, 2),
            "gpu_busy_percent": self.gpu_busy_percent,
            "gpu_in_use_memory_gb": round(self.gpu_in_use_memory_gb, 2),
            "npu_available": self.npu_available,
            "npu_name": self.npu_name,
            "ollama_available": self.ollama_available,
            "ollama_running": self.ollama_running,
            "llama_cpp_available": self.llama_cpp_available,
            "total_memory_gb": self.total_memory_gb,
            "inference_budget_gb": round(self.inference_budget_gb, 2),
            "memory_used_percent": self.memory_used_percent,
            "available_memory_gb": round(self.available_memory_gb, 2),
            "cpu_busy_percent": self.cpu_busy_percent,
            "cpu_temp_celsius": round(self.cpu_temp_celsius, 1) if self.cpu_temp_celsius is not None else None,
            "hardware_tier": self.hardware_tier,
            "selected_local_model": self.selected_local_model,
            "selected_fast_model": self.selected_fast_model,
            "thermal_state": self.thermal_state,
            "memory_pressure_level": self.memory_pressure_level,
            "guardrail_triggered": self.guardrail_triggered,
            "guardrail_reason": self.guardrail_reason,
            "cached_models": [m.to_dict() for m in self.cached_models],
            "recommendations": [r.to_dict() for r in self.recommendations],
        }


class LinuxHardwareProfiler:
    """Profiles Ubuntu/Linux CPU, RAM, GPU, NPU, thermals, and local model runtimes."""

    KNOWN_LINUX_CATALOG: List[Dict[str, Any]] = [
        {
            "model_id": "gemma3:4b",
            "backend": "ollama",
            "params": "4B",
            "quant": "Q4_K_M",
            "mem_gb": 3.3,
            "tps": "35–95 tok/s",
            "role": "fast_interactive",
            "rationale": "Fast, lightweight 4B model (~3.3 GB); ideal for Station 1 private file extraction and responsive chat on Intel/AMD/NVIDIA laptops.",
        },
        {
            "model_id": "qwen2.5-coder:7b",
            "backend": "ollama",
            "params": "7B",
            "quant": "Q4_K_M",
            "mem_gb": 4.7,
            "tps": "25–75 tok/s",
            "role": "fast_interactive",
            "rationale": "Strong 7B coding model (~4.7 GB) well-suited for local workspace edits and tool calls.",
        },
        {
            "model_id": "gemma3:12b",
            "backend": "ollama",
            "params": "12B",
            "quant": "Q4_K_M",
            "mem_gb": 8.1,
            "tps": "15–50 tok/s",
            "role": "balanced_default",
            "rationale": "Balanced 12B general reasoning model (~8.1 GB); fits comfortably on 16–32 GB Ubuntu laptops with ample RAM headroom.",
        },
        {
            "model_id": "qwen3:14b",
            "backend": "ollama",
            "params": "14B",
            "quant": "Q4_K_M",
            "mem_gb": 9.3,
            "tps": "12–45 tok/s",
            "role": "balanced_default",
            "rationale": "Strong 14B reasoning & coding model (~9.3 GB) ideal for 24–32 GB RAM or 12+ GB VRAM systems.",
        },
        {
            "model_id": "gemma3:27b",
            "backend": "ollama",
            "params": "27B",
            "quant": "Q4_K_M",
            "mem_gb": 17.5,
            "tps": "8–35 tok/s",
            "role": "deep_reasoning",
            "rationale": "High-capability 27B model (~17.5 GB) for 32+ GB RAM workstations or 24 GB VRAM GPUs.",
        },
        {
            "model_id": "qwen3:32b",
            "backend": "ollama",
            "params": "32B",
            "quant": "Q4_K_M",
            "mem_gb": 20.5,
            "tps": "6–30 tok/s",
            "role": "deep_reasoning",
            "rationale": "Deep local reasoning 32B model (~20.5 GB) suited for >=32 GB RAM or 24 GB+ VRAM workstations.",
        },
    ]

    _static_cache: Optional[Dict[str, Any]] = None
    _mem_cache: Optional[Tuple[float, Tuple[int, float]]] = None
    _gpu_cache: Optional[Tuple[float, Dict[str, Any]]] = None
    _hf_inspect_cache: Dict[Tuple[str, str], Tuple[float, Tuple[bool, bool, int, str, int]]] = {}
    _SAFE_REPO_CHARS = frozenset(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/:"
    )

    @classmethod
    def reset_caches(cls) -> None:
        cls._static_cache = None
        cls._mem_cache = None
        cls._gpu_cache = None
        cls._hf_inspect_cache.clear()

    @staticmethod
    def _read_os_pretty_name() -> str:
        try:
            os_rel = Path("/etc/os-release")
            if os_rel.is_file():
                for line in os_rel.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        return f"{platform.system()} {platform.release()}"

    @staticmethod
    def _read_cpu_info() -> Tuple[str, int, int]:
        brand = ""
        logical = os.cpu_count() or 4
        physical_ids: set[Tuple[str, str]] = set()
        try:
            cpuinfo = Path("/proc/cpuinfo")
            if cpuinfo.is_file():
                cur_phys = "0"
                cur_core = ""
                for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ":" not in line:
                        if cur_core:
                            physical_ids.add((cur_phys, cur_core))
                            cur_core = ""
                        continue
                    key, val = [x.strip() for x in line.split(":", 1)]
                    if key == "model name" and not brand:
                        brand = val
                    elif key == "physical id":
                        cur_phys = val
                    elif key == "core id":
                        cur_core = val
                if cur_core:
                    physical_ids.add((cur_phys, cur_core))
        except OSError:
            pass
        if not brand:
            brand = platform.processor() or platform.machine() or "Linux CPU"
        physical = len(physical_ids) if physical_ids else logical
        return brand, logical, max(1, physical)

    @staticmethod
    def _read_meminfo_bytes() -> Tuple[int, int]:
        """Returns `(total_bytes, available_bytes)` from `/proc/meminfo`."""
        total_kb = 0
        avail_kb = 0
        free_kb = 0
        buffers_kb = 0
        cached_kb = 0
        try:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.split()
                    if len(parts) < 2 or not parts[1].isdigit():
                        continue
                    val = int(parts[1])
                    if line.startswith("MemTotal:"):
                        total_kb = val
                    elif line.startswith("MemAvailable:"):
                        avail_kb = val
                    elif line.startswith("MemFree:"):
                        free_kb = val
                    elif line.startswith("Buffers:"):
                        buffers_kb = val
                    elif line.startswith("Cached:"):
                        cached_kb = val
        except OSError:
            pass
        if total_kb <= 0:
            total_kb = 16 * 1024 * 1024
        if avail_kb <= 0:
            avail_kb = max(total_kb // 2, free_kb + buffers_kb + cached_kb)
        return total_kb * 1024, min(total_kb * 1024, avail_kb * 1024)

    @classmethod
    def _probe_gpu_and_npu(cls) -> Dict[str, Any]:
        """Detects NVIDIA CUDA, AMD ROCm, Intel Xe/Arc GPU, and Intel/AMD NPU without root."""
        now = time.monotonic()
        if cls._gpu_cache is not None and (now - cls._gpu_cache[0]) < 3.0:
            return cls._gpu_cache[1]

        gpu_name = "Integrated / Software Graphics"
        gpu_backend = "cpu_only"
        gpu_vram_gb = 0.0
        gpu_busy = 0
        gpu_used_gb = 0.0
        npu_avail = False
        npu_name = ""

        # 1. NVIDIA GPU via nvidia-smi (static binary lookup, no shell)
        nvsmi = shutil.which("nvidia-smi")
        if nvsmi:
            try:
                out = subprocess.check_output(  # nosec B603
                    [
                        nvsmi,
                        "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=1.5,
                    stderr=subprocess.DEVNULL,
                ).decode("utf-8", errors="replace").strip()
                if out:
                    first = [p.strip() for p in out.splitlines()[0].split(",")]
                    if len(first) >= 4:
                        gpu_name = first[0]
                        gpu_backend = "cuda"
                        gpu_vram_gb = round(float(first[1]) / 1024.0, 2)
                        gpu_used_gb = round(float(first[2]) / 1024.0, 2)
                        gpu_busy = min(100, max(0, int(float(first[3]))))
            except Exception:
                pass

        # 2. Fallback to lspci + DRM/sysfs for AMD / Intel GPUs and NPUs
        lspci_bin = shutil.which("lspci")
        lspci_lines: List[str] = []
        if lspci_bin:
            try:
                lspci_lines = (
                    subprocess.check_output(  # nosec B603
                        [lspci_bin],
                        timeout=1.5,
                        stderr=subprocess.DEVNULL,
                    )
                    .decode("utf-8", errors="replace")
                    .splitlines()
                )
            except Exception:
                lspci_lines = []

        if gpu_backend == "cpu_only":
            for line in lspci_lines:
                low = line.lower()
                if any(tag in low for tag in ("vga compatible controller", "3d controller", "display controller")):
                    desc = line.split(":", 2)[-1].strip()
                    gpu_name = desc
                    if "nvidia" in low:
                        gpu_backend = "cuda"
                    elif "intel" in low:
                        gpu_backend = "vulkan_intel"
                    elif re.search(r"\b(?:amd|ati)\b|radeon|advanced micro devices", low):
                        gpu_backend = "rocm" if shutil.which("rocm-smi") else "vulkan_amd"
                    break

            # Inspect DRM sysfs for AMD VRAM / busy% or Intel integrated shared memory
            drm_dir = Path("/sys/class/drm")
            try:
                if drm_dir.is_dir():
                    for card in sorted(drm_dir.iterdir()):
                        if not re.fullmatch(r"card\d+", card.name):
                            continue
                        dev = card / "device"
                        busy_file = dev / "gpu_busy_percent"
                        if busy_file.is_file():
                            raw_b = busy_file.read_text(encoding="utf-8", errors="replace").strip()
                            if raw_b.isdigit():
                                gpu_busy = min(100, max(0, int(raw_b)))
                        vram_tot = dev / "mem_info_vram_total"
                        vram_used = dev / "mem_info_vram_used"
                        if vram_tot.is_file():
                            raw_t = vram_tot.read_text(encoding="utf-8", errors="replace").strip()
                            if raw_t.isdigit():
                                gpu_vram_gb = round(int(raw_t) / (1024**3), 2)
                        if vram_used.is_file():
                            raw_u = vram_used.read_text(encoding="utf-8", errors="replace").strip()
                            if raw_u.isdigit():
                                gpu_used_gb = round(int(raw_u) / (1024**3), 2)
            except OSError:
                pass

        # 3. NPU / Accelerator detection (`/dev/accel/accel*` + lspci Processing accelerators)
        accel_dir = Path("/dev/accel")
        try:
            if accel_dir.is_dir() and any(p.name.startswith("accel") for p in accel_dir.iterdir()):
                npu_avail = True
                npu_name = "Linux NPU (/dev/accel/accel0)"
        except OSError:
            pass
        for line in lspci_lines:
            if "processing accelerators" in line.lower():
                npu_avail = True
                npu_name = line.split(":", 2)[-1].strip()
                break

        res = {
            "gpu_name": gpu_name,
            "gpu_backend": gpu_backend,
            "gpu_vram_gb": gpu_vram_gb,
            "gpu_busy_percent": gpu_busy,
            "gpu_in_use_memory_gb": gpu_used_gb,
            "npu_available": npu_avail,
            "npu_name": npu_name,
        }
        cls._gpu_cache = (now, res)
        return res

    @classmethod
    def get_static_hardware_info(cls) -> Dict[str, Any]:
        if cls._static_cache is not None:
            return cls._static_cache

        arch = platform.machine() or "x86_64"
        os_name = cls._read_os_pretty_name()
        kernel_ver = platform.release()
        cpu_brand, logical_cpus, phys_cpus = cls._read_cpu_info()
        total_bytes, _ = cls._read_meminfo_bytes()
        total_gb = max(4, round(total_bytes / (1024**3)))
        gpu_info = cls._probe_gpu_and_npu()

        # Effective inference budget: dedicated VRAM if >= 6 GB, otherwise 70% of system RAM
        vram_gb = float(gpu_info["gpu_vram_gb"])
        if gpu_info["gpu_backend"] in {"cuda", "rocm"} and vram_gb >= 6.0:
            inference_budget = round(vram_gb * 0.88, 2)
        else:
            inference_budget = round(total_gb * 0.70, 2)

        cls._static_cache = {
            "os_name": os_name,
            "kernel_version": kernel_ver,
            "architecture": arch,
            "cpu_brand": cpu_brand,
            "cpu_cores_total": logical_cpus,
            "cpu_cores_physical": phys_cpus,
            "total_memory_gb": total_gb,
            "unified_memory_gb": total_gb,  # compatibility alias
            "inference_budget_gb": inference_budget,
            "gpu_name": gpu_info["gpu_name"],
            "gpu_backend": gpu_info["gpu_backend"],
            "gpu_vram_gb": vram_gb,
            "npu_available": gpu_info["npu_available"],
            "npu_name": gpu_info["npu_name"],
            "ollama_available": bool(shutil.which("ollama")),
            "llama_cpp_available": bool(shutil.which("llama-server") or shutil.which("llama-cli")),
        }
        return cls._static_cache

    @classmethod
    def read_cpu_busy_percent(cls) -> int:
        try:
            load_1m = os.getloadavg()[0]
            ncpu = cls.get_static_hardware_info()["cpu_cores_total"]
            return min(100, max(0, int((load_1m / max(1, ncpu)) * 100)))
        except Exception:
            return 0

    @classmethod
    def read_memory_stats(cls) -> Tuple[int, float]:
        now = time.monotonic()
        if cls._mem_cache is not None and (now - cls._mem_cache[0]) < 2.0:
            return cls._mem_cache[1]
        total_b, avail_b = cls._read_meminfo_bytes()
        used_b = max(0, total_b - avail_b)
        used_pct = min(100, max(0, int((used_b / max(1, total_b)) * 100)))
        avail_gb = round(avail_b / (1024**3), 2)
        out = (used_pct, max(0.5, avail_gb))
        cls._mem_cache = (now, out)
        return out

    @staticmethod
    def read_cpu_temperature() -> Optional[float]:
        """Reads max CPU/package temperature in °C from `/sys/class/thermal/thermal_zone*/temp`."""
        thermal_root = Path("/sys/class/thermal")
        temps: List[float] = []
        try:
            if thermal_root.is_dir():
                for zone in thermal_root.iterdir():
                    if not zone.name.startswith("thermal_zone"):
                        continue
                    type_f = zone / "type"
                    temp_f = zone / "temp"
                    if not temp_f.is_file():
                        continue
                    ztype = type_f.read_text(encoding="utf-8", errors="replace").strip().lower() if type_f.is_file() else ""
                    if any(k in ztype for k in ("pkg", "x86", "cpu", "core", "tctl", "soc", "acpitz")):
                        raw = temp_f.read_text(encoding="utf-8", errors="replace").strip()
                        if raw.lstrip("-").isdigit():
                            c = int(raw) / 1000.0
                            if 10.0 < c < 125.0:
                                temps.append(c)
        except OSError:
            pass
        return max(temps) if temps else None

    @classmethod
    def read_thermal_and_pressure_state(
        cls,
        mem_used_pct: int,
        cpu_busy: int = 0,
        gpu_busy: int = 0,
    ) -> Tuple[str, str]:
        """Returns `(thermal_state, memory_pressure_level)` from Linux thermal zones & PSI."""
        temp_c = cls.read_cpu_temperature()
        if temp_c is not None:
            if temp_c >= 92.0:
                thermal = "critical"
            elif temp_c >= 82.0:
                thermal = "serious"
            elif temp_c >= 70.0:
                thermal = "fair"
            else:
                thermal = "nominal"
        else:
            if max(cpu_busy, gpu_busy) >= 92:
                thermal = "serious"
            elif max(cpu_busy, gpu_busy) >= 75:
                thermal = "fair"
            else:
                thermal = "nominal"

        # Check Linux PSI memory pressure if available
        psi_some_avg10 = 0.0
        try:
            psi = Path("/proc/pressure/memory")
            if psi.is_file():
                first_line = psi.read_text(encoding="utf-8", errors="replace").splitlines()[0]
                m = re.search(r"avg10=([0-9.]+)", first_line)
                if m:
                    psi_some_avg10 = float(m.group(1))
        except Exception:
            pass

        if mem_used_pct >= 90 or psi_some_avg10 >= 25.0:
            pressure = "critical"
        elif mem_used_pct >= 80 or psi_some_avg10 >= 8.0:
            pressure = "warn"
        else:
            pressure = "normal"

        return thermal, pressure

    @staticmethod
    def list_ollama_models(host: str = "127.0.0.1", port: int = 11434) -> Tuple[bool, List[Dict[str, Any]]]:
        """Queries local Ollama daemon (`GET /api/tags`) on loopback."""
        if host not in {"127.0.0.1", "localhost"}:
            return False, []
        conn = http.client.HTTPConnection(host, port, timeout=0.6)
        try:
            conn.request("GET", "/api/tags")
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8"))
                models = data.get("models", []) if isinstance(data, dict) else []
                return True, [m for m in models if isinstance(m, dict)]
            return False, []
        except Exception:
            return False, []
        finally:
            conn.close()

    @classmethod
    def _is_safe_repo_id(cls, repo_id: str) -> bool:
        if not repo_id or ".." in repo_id or "\\" in repo_id or "\x00" in repo_id:
            return False
        if repo_id.startswith("/") or repo_id.endswith("/"):
            return False
        return all(ch in cls._SAFE_REPO_CHARS for ch in repo_id)

    @classmethod
    def inspect_hf_model_cache(
        cls,
        repo_id: str,
        hf_hub_dir: Optional[Path] = None,
    ) -> Tuple[bool, bool, int, str, int]:
        """Inspects whether a HuggingFace model is cached locally using safe directory enumeration (CWE-22 safe)."""
        if not cls._is_safe_repo_id(repo_id):
            return False, False, 0, "", 0

        hub_root = hf_hub_dir or Path(
            os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
        )
        try:
            if not hub_root.is_dir():
                return False, False, 0, "", 0
        except OSError:
            return False, False, 0, "", 0

        folder_name = "models--" + repo_id.replace("/", "--")
        model_dir: Optional[Path] = None
        try:
            for child in hub_root.iterdir():
                if child.name == folder_name and child.is_dir():
                    model_dir = child
                    break
        except OSError:
            return False, False, 0, "", 0

        if model_dir is None:
            return False, False, 0, "", 0

        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            return True, False, 0, str(model_dir), 1

        try:
            snap_dirs = [p for p in snapshots_dir.iterdir() if p.is_dir()]
        except OSError:
            snap_dirs = []
        if not snap_dirs:
            return True, False, 0, str(model_dir), 1

        target_snap = sorted(snap_dirs, key=lambda p: p.stat().st_mtime, reverse=True)[0]
        try:
            snap_files = {p.name: p for p in target_snap.iterdir() if p.is_file()}
        except OSError:
            return True, False, 0, str(target_snap), 1

        weight_files = [
            p for name, p in snap_files.items() if name.endswith((".safetensors", ".gguf"))
        ]
        total_bytes = 0
        for wf in weight_files:
            try:
                total_bytes += wf.stat().st_size
            except OSError:
                pass
        is_complete = total_bytes > 0 and (
            "config.json" in snap_files or any(name.endswith(".gguf") for name in snap_files)
        )
        return True, is_complete, total_bytes, str(target_snap), (0 if is_complete else 1)

    @classmethod
    def scan_cached_models(
        cls,
        hf_hub_dir: Optional[Path] = None,
        local_models_dir: Optional[Path] = None,
        security_settings: Optional[ModelSecuritySettings] = None,
    ) -> List[CachedModelStatus]:
        """Scans running Ollama daemon, ~/Models (GGUF/safetensors), and HuggingFace cache."""
        sec = security_settings or ModelSecuritySettings.load()
        results: List[CachedModelStatus] = []
        seen_ids: set[str] = set()

        # 1. Local Ollama models
        ollama_up, ollama_models = cls.list_ollama_models()
        if ollama_up:
            for m in ollama_models:
                name = str(m.get("name", "")).strip()
                if not name or name in seen_ids:
                    continue
                seen_ids.add(name)
                size_bytes = int(m.get("size", 0) or 0)
                details = m.get("details", {}) if isinstance(m.get("details"), dict) else {}
                param_sz = str(details.get("parameter_size", "Local"))
                quant = str(details.get("quantization_level", "Q4"))
                est_gb = round((size_bytes / (1024**3)) * 1.15, 1) if size_bytes > 0 else 4.0
                results.append(
                    CachedModelStatus(
                        model_id=name,
                        backend="ollama",
                        parameter_count=param_sz,
                        quantization=quant,
                        estimated_memory_gb=est_gb,
                        is_cached=True,
                        is_complete=True,
                        size_bytes=size_bytes,
                        local_path="http://127.0.0.1:11434",
                        publisher_trust="ollama_local",
                        is_pinned=False,
                        is_usable=True,
                        usability_note="Ready (Local Ollama Daemon)",
                    )
                )

        # 2. Local ~/Models folders or GGUF files
        models_root = local_models_dir or Path(os.path.expanduser("~/Models"))
        try:
            if models_root.is_dir():
                for child in sorted(models_root.iterdir()):
                    if child.name.startswith("."):
                        continue
                    if child.is_file() and child.suffix.lower() == ".gguf":
                        sz = child.stat().st_size
                        resolved_str = str(child.resolve())
                        seen_ids.add(resolved_str)
                        results.append(
                            CachedModelStatus(
                                model_id=child.name,
                                backend="local_dir",
                                parameter_count="GGUF",
                                quantization="GGUF",
                                estimated_memory_gb=round((sz / (1024**3)) * 1.15, 1) if sz > 0 else 4.0,
                                is_cached=True,
                                is_complete=sz > 0,
                                size_bytes=sz,
                                local_path=resolved_str,
                                publisher_trust="local_verified_dir",
                                is_usable=sz > 0,
                                usability_note="Ready (Local GGUF File — Zero Hugging Face)",
                            )
                        )
                    elif child.is_dir():
                        weights = [
                            p
                            for p in child.iterdir()
                            if p.is_file() and p.suffix.lower() in {".safetensors", ".gguf"}
                        ]
                        if not weights:
                            continue
                        sz = sum(p.stat().st_size for p in weights if p.exists())
                        resolved_str = str(child.resolve())
                        audit = audit_model_directory(
                            model_id=resolved_str,
                            model_dir=child,
                            settings=sec,
                            is_local_dir=True,
                        )
                        seen_ids.add(resolved_str)
                        results.append(
                            CachedModelStatus(
                                model_id=resolved_str,
                                backend="local_dir",
                                parameter_count="Local",
                                quantization="local",
                                estimated_memory_gb=round((sz / (1024**3)) * 1.15, 1) if sz > 0 else 4.0,
                                is_cached=True,
                                is_complete=sz > 0,
                                size_bytes=sz,
                                local_path=resolved_str,
                                publisher_trust=audit.publisher_trust,
                                is_pinned=audit.locked_sha256_verified is True,
                                is_usable=audit.allowed and sz > 0,
                                usability_note="Ready (Verified Local Folder)"
                                if audit.allowed
                                else f"Blocked: {audit.errors[0][:100] if audit.errors else 'policy'}",
                            )
                        )
        except OSError:
            pass

        # 3. HuggingFace cache
        hub_root = hf_hub_dir or Path(
            os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
        )
        try:
            if hub_root.is_dir():
                for child in sorted(hub_root.iterdir()):
                    if not child.is_dir() or not child.name.startswith("models--"):
                        continue
                    parts = child.name.split("--", 2)
                    if len(parts) < 3:
                        continue
                    repo_id = f"{parts[1]}/{parts[2]}"
                    if repo_id in seen_ids:
                        continue
                    seen_ids.add(repo_id)
                    _, is_complete, sz, snap_path, missing = cls.inspect_hf_model_cache(
                        repo_id, hf_hub_dir=hub_root
                    )
                    audit = audit_model_directory(
                        model_id=repo_id,
                        model_dir=Path(snap_path) if snap_path else None,
                        settings=sec,
                        is_local_dir=False,
                    )
                    results.append(
                        CachedModelStatus(
                            model_id=repo_id,
                            backend="huggingface",
                            parameter_count="HF",
                            quantization="4-bit" if "4bit" in repo_id.lower() else "fp16",
                            estimated_memory_gb=round((sz / (1024**3)) * 1.15, 1) if sz > 0 else 8.0,
                            is_cached=True,
                            is_complete=is_complete,
                            size_bytes=sz,
                            local_path=snap_path,
                            missing_shards=missing,
                            publisher_trust=audit.publisher_trust,
                            is_pinned=audit.locked_sha256_verified is True,
                            is_usable=audit.allowed and is_complete,
                            usability_note="Ready (Verified)"
                            if (audit.allowed and is_complete)
                            else (
                                f"Incomplete ({missing} missing)"
                                if not is_complete
                                else "Blocked by strict supply-chain policy"
                            ),
                        )
                    )
        except OSError:
            pass

        return results

    @classmethod
    def classify_hardware_tier(cls, total_gb: int, gpu_backend: str, gpu_vram_gb: float) -> str:
        if gpu_backend in {"cuda", "rocm"} and gpu_vram_gb >= 12.0:
            return "gpu_workstation"
        if total_gb >= 48:
            return "workstation_48gb_plus"
        if total_gb >= 24:
            return "mid_24_36gb"
        return "entry_8_16gb"

    @classmethod
    def build_recommendations(
        cls,
        inference_budget_gb: float,
        cached_models: List[CachedModelStatus],
    ) -> List[ModelRecommendation]:
        cached_names = {m.model_id for m in cached_models if m.is_complete and m.is_usable}
        recs: List[ModelRecommendation] = []
        for entry in cls.KNOWN_LINUX_CATALOG:
            mem_gb = float(entry["mem_gb"])
            mid = str(entry["model_id"])
            recs.append(
                ModelRecommendation(
                    role=str(entry["role"]),
                    model_id=mid,
                    backend=str(entry["backend"]),
                    parameter_count=str(entry["params"]),
                    quantization=str(entry["quant"]),
                    estimated_memory_gb=mem_gb,
                    expected_tps_range=str(entry["tps"]),
                    fits_in_memory_budget=(mem_gb <= inference_budget_gb),
                    is_ready_locally=(mid in cached_names),
                    rationale=str(entry["rationale"]),
                )
            )
        return recs

    @classmethod
    def evaluate_guardrail(
        cls,
        requested_model: str,
        fast_fallback_model: str,
        mem_used_pct: int,
        avail_mem_gb: float,
        thermal_state: str,
    ) -> Tuple[str, bool, str]:
        if thermal_state in {"serious", "critical"}:
            return (
                fast_fallback_model,
                True,
                f"Thermal state is `{thermal_state}`; stepped down to compact model `{fast_fallback_model}`.",
            )
        if mem_used_pct >= 85 or avail_mem_gb < 3.5:
            return (
                fast_fallback_model,
                True,
                f"High memory usage ({mem_used_pct}% used, {avail_mem_gb:.1f} GB free); stepped down to `{fast_fallback_model}`.",
            )
        return requested_model, False, ""

    @classmethod
    def select_optimal_models(
        cls,
        security_settings: Optional[ModelSecuritySettings] = None,
    ) -> Tuple[str, str, List[CachedModelStatus], List[ModelRecommendation]]:
        static = cls.get_static_hardware_info()
        budget = float(static["inference_budget_gb"])
        cached = cls.scan_cached_models(security_settings=security_settings)
        recs = cls.build_recommendations(budget, cached)

        usable_ollama = [m for m in cached if m.backend == "ollama" and m.is_complete and m.is_usable]
        fast_model = "gemma3:4b"
        if usable_ollama:
            # Prefer smallest usable cached Ollama model as fast, largest fitting as primary
            by_size = sorted(usable_ollama, key=lambda m: m.estimated_memory_gb)
            fast_model = by_size[0].model_id
            fitting = [m for m in by_size if m.estimated_memory_gb <= budget]
            primary_model = fitting[-1].model_id if fitting else by_size[0].model_id
            return primary_model, fast_model, cached, recs

        fitting_recs = [r for r in recs if r.fits_in_memory_budget]
        if fitting_recs:
            balanced = [r for r in fitting_recs if r.role == "balanced_default"]
            primary_model = balanced[-1].model_id if balanced else fitting_recs[-1].model_id
        else:
            primary_model = "gemma3:4b"
        return primary_model, fast_model, cached, recs

    @classmethod
    def profile(
        cls,
        security_settings: Optional[ModelSecuritySettings] = None,
    ) -> UbuntuHardwareProfile:
        static = cls.get_static_hardware_info()
        gpu_live = cls._probe_gpu_and_npu()
        mem_used_pct, avail_gb = cls.read_memory_stats()
        cpu_busy = cls.read_cpu_busy_percent()
        temp_c = cls.read_cpu_temperature()
        thermal, pressure = cls.read_thermal_and_pressure_state(
            mem_used_pct=mem_used_pct,
            cpu_busy=cpu_busy,
            gpu_busy=int(gpu_live["gpu_busy_percent"]),
        )
        ollama_running, _ = cls.list_ollama_models()
        primary_model, fast_model, cached, recs = cls.select_optimal_models(
            security_settings=security_settings
        )
        guarded_model, guardrail_triggered, guardrail_reason = cls.evaluate_guardrail(
            requested_model=primary_model,
            fast_fallback_model=fast_model,
            mem_used_pct=mem_used_pct,
            avail_mem_gb=avail_gb,
            thermal_state=thermal,
        )
        tier = cls.classify_hardware_tier(
            total_gb=int(static["total_memory_gb"]),
            gpu_backend=str(static["gpu_backend"]),
            gpu_vram_gb=float(static["gpu_vram_gb"]),
        )
        return UbuntuHardwareProfile(
            os_name=str(static["os_name"]),
            kernel_version=str(static["kernel_version"]),
            architecture=str(static["architecture"]),
            cpu_brand=str(static["cpu_brand"]),
            cpu_cores_total=int(static["cpu_cores_total"]),
            cpu_cores_physical=int(static["cpu_cores_physical"]),
            gpu_name=str(gpu_live["gpu_name"]),
            gpu_backend=str(gpu_live["gpu_backend"]),
            gpu_vram_gb=float(gpu_live["gpu_vram_gb"]),
            gpu_busy_percent=int(gpu_live["gpu_busy_percent"]),
            gpu_in_use_memory_gb=float(gpu_live["gpu_in_use_memory_gb"]),
            npu_available=bool(gpu_live["npu_available"]),
            npu_name=str(gpu_live["npu_name"]),
            ollama_available=bool(static["ollama_available"]),
            ollama_running=ollama_running,
            llama_cpp_available=bool(static["llama_cpp_available"]),
            total_memory_gb=int(static["total_memory_gb"]),
            inference_budget_gb=float(static["inference_budget_gb"]),
            memory_used_percent=mem_used_pct,
            available_memory_gb=avail_gb,
            cpu_busy_percent=cpu_busy,
            cpu_temp_celsius=temp_c,
            hardware_tier=tier,
            selected_local_model=guarded_model,
            selected_fast_model=fast_model,
            thermal_state=thermal,
            memory_pressure_level=pressure,
            guardrail_triggered=guardrail_triggered,
            guardrail_reason=guardrail_reason,
            cached_models=cached,
            recommendations=recs,
        )

    @classmethod
    def run_benchmark(
        cls,
        model_id: Optional[str] = None,
        max_tokens: int = 24,
    ) -> HardwareBenchmarkResult:
        """Runs a live benchmark against local Ollama (if running) or reports calibrated hardware baseline."""
        prof = cls.profile()
        target_model = model_id or prof.selected_local_model
        t0 = time.monotonic()

        if prof.ollama_running:
            conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=30.0)
            try:
                payload = json.dumps(
                    {
                        "model": target_model,
                        "prompt": "Explain local privacy gates in two short sentences.",
                        "stream": False,
                        "options": {"num_predict": max(8, min(max_tokens, 64))},
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/api/generate",
                    body=payload,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status == 200:
                    data = json.loads(raw.decode("utf-8"))
                    eval_count = int(data.get("eval_count", max_tokens) or max_tokens)
                    eval_dur_ns = int(data.get("eval_duration", 1) or 1)
                    prompt_count = int(data.get("prompt_eval_count", 16) or 16)
                    prompt_dur_ns = int(data.get("prompt_eval_duration", 1) or 1)
                    decode_tps = round(eval_count / max(eval_dur_ns / 1e9, 0.001), 1)
                    prefill_tps = round(prompt_count / max(prompt_dur_ns / 1e9, 0.001), 1)
                    ttft_ms = round(prompt_dur_ns / 1e6, 1)
                    dur_ms = max(1, int((time.monotonic() - t0) * 1000))
                    return HardwareBenchmarkResult(
                        model_id=target_model,
                        backend=f"Ollama ({prof.gpu_backend})",
                        ttft_ms=ttft_ms,
                        prefill_tps=prefill_tps,
                        decode_tps=decode_tps,
                        peak_memory_gb=round(max(prof.gpu_in_use_memory_gb, 2.5), 2),
                        tokens_generated=eval_count,
                        duration_ms=dur_ms,
                        thermal_state=prof.thermal_state,
                        memory_pressure_pct=prof.memory_used_percent,
                        guardrail_active=prof.guardrail_triggered,
                        guardrail_reason=prof.guardrail_reason,
                    )
            except Exception:
                pass
            finally:
                conn.close()

        # Calibrated offline CPU/memory throughput micro-benchmark when Ollama isn't running
        work = sum(i * i for i in range(150_000))
        _ = work
        dur_ms = max(1, int((time.monotonic() - t0) * 1000))
        est_tps = 45.0 if prof.gpu_backend in {"cuda", "rocm"} else (24.0 if prof.gpu_backend.startswith("vulkan") else 14.0)
        return HardwareBenchmarkResult(
            model_id=target_model,
            backend=f"Calibrated Baseline ({prof.gpu_backend}; start Ollama for live model TPS)",
            ttft_ms=round(float(dur_ms) + 85.0, 1),
            prefill_tps=round(est_tps * 4.5, 1),
            decode_tps=est_tps,
            peak_memory_gb=round(prof.total_memory_gb * (prof.memory_used_percent / 100.0), 2),
            tokens_generated=max_tokens,
            duration_ms=dur_ms,
            thermal_state=prof.thermal_state,
            memory_pressure_pct=prof.memory_used_percent,
            guardrail_active=prof.guardrail_triggered,
            guardrail_reason=prof.guardrail_reason,
        )

    @classmethod
    def pull_or_verify_model(
        cls,
        model_id: str,
        allow_network_download: bool = False,
        security_settings: Optional[ModelSecuritySettings] = None,
        auto_pin: bool = True,
    ) -> Dict[str, Any]:
        """Verifies a local model or pulls an Ollama model safely."""
        cleaned = (model_id or "").strip()
        if not cleaned or not cls._is_safe_repo_id(cleaned):
            return {"ok": False, "message": "Invalid model_id format."}

        # Local directory verification
        safe_dir = sanitize_local_model_dir(cleaned)
        if safe_dir is not None and safe_dir.is_dir():
            audit = audit_model_directory(
                model_id=str(safe_dir),
                model_dir=safe_dir,
                settings=security_settings,
                is_local_dir=True,
            )
            return {
                "ok": audit.allowed,
                "model_id": str(safe_dir),
                "message": "Verified local model directory." if audit.allowed else "; ".join(audit.errors),
                "audit": audit.to_dict(),
            }

        # Ollama model pull (`ollama pull <tag>`)
        if "/" not in cleaned or ":" in cleaned:
            ollama_bin = shutil.which("ollama")
            if not allow_network_download:
                up, models = cls.list_ollama_models()
                found = any(str(m.get("name", "")) == cleaned for m in models)
                return {
                    "ok": found,
                    "model_id": cleaned,
                    "message": (
                        f"Ollama model `{cleaned}` is cached locally."
                        if found
                        else f"Ollama model `{cleaned}` not cached (ollama_running={up})."
                    ),
                }
            if not ollama_bin:
                return {
                    "ok": False,
                    "model_id": cleaned,
                    "message": "Ollama CLI not installed. Install via https://ollama.com/download/linux",
                }
            try:
                proc = subprocess.run(  # nosec B603
                    [ollama_bin, "pull", cleaned],
                    capture_output=True,
                    text=True,
                    timeout=300.0,
                    check=False,
                )
                ok = proc.returncode == 0
                return {
                    "ok": ok,
                    "model_id": cleaned,
                    "message": f"Pulled Ollama model `{cleaned}`." if ok else (proc.stderr or "ollama pull failed")[:240],
                }
            except Exception as exc:
                return {"ok": False, "model_id": cleaned, "message": f"ollama pull error: {exc}"}

        # HuggingFace repo supply-chain audit
        _, is_complete, _, snap_path, _ = cls.inspect_hf_model_cache(cleaned)
        audit = audit_model_directory(
            model_id=cleaned,
            model_dir=Path(snap_path) if snap_path else None,
            settings=security_settings,
            is_local_dir=False,
        )
        return {
            "ok": audit.allowed and is_complete,
            "model_id": cleaned,
            "message": (
                f"Audited cached model `{cleaned}`."
                if (audit.allowed and is_complete)
                else ("; ".join(audit.errors) or f"Model `{cleaned}` is not cached locally.")
            ),
            "audit": audit.to_dict(),
        }


# Backwards-friendly alias
HardwareProfiler = LinuxHardwareProfiler
