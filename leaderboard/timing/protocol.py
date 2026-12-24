"""Core protocol, hardware telemetry, precision control, and statistics for GPU timing benchmarks."""

from __future__ import annotations

import math
import os
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

WORKER_RESULT_PREFIX = "WORKER_RESULT:"

OOM_PATTERNS = (
    "cuda out of memory",
    "outofmemoryerror",
    "out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "cuda error: out of memory",
    "hip out of memory",
    "mps backend out of memory",
    "not enough memory",
)


def is_oom_error(text: str | None, returncode: int | None = None) -> bool:
    """Return True if an error message or process exit code indicates OOM."""
    if returncode in (-9, 137):
        return True
    if not text:
        return False
    low = text.lower()
    return any(pat in low for pat in OOM_PATTERNS)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def visible_gpu_id(gpu_index: int) -> str:
    """The id nvidia-smi knows the gpu_index-th visible GPU by.

    nvidia-smi ignores CUDA_VISIBLE_DEVICES, so on a shared node, where Slurm may hand out GPU 3, index 0 would
    read another job's GPU.
    """
    visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    return visible[gpu_index] if gpu_index < len(visible) else str(gpu_index)


def query_nvidia_smi(gpu_index: int = 0) -> dict[str, Any]:
    """Query GPU metadata using nvidia-smi (does not require PyTorch)."""
    fields = [
        "index",
        "name",
        "uuid",
        "memory.total",
        "memory.used",
        "memory.free",
        "driver_version",
        "power.limit",
        "temperature.gpu",
    ]
    cmd = [
        "nvidia-smi",
        f"--id={visible_gpu_id(gpu_index)}",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "error": proc.stderr.strip() or f"rc={proc.returncode}"}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < len(fields):
            return {"available": False, "error": f"unexpected nvidia-smi output: {proc.stdout!r}"}

        def _f(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        mem_total_mib = _f(parts[3])
        mem_used_mib = _f(parts[4])
        mem_free_mib = _f(parts[5])
        return {
            "available": True,
            "gpu_index": int(parts[0]),
            "name": parts[1],
            "uuid": parts[2],
            "memory_total_mib": mem_total_mib,
            "memory_total_gb": round(mem_total_mib / 1024.0, 3) if mem_total_mib is not None else None,
            "memory_used_mib": mem_used_mib,
            "memory_free_mib": mem_free_mib,
            "memory_free_gb": round(mem_free_mib / 1024.0, 3) if mem_free_mib is not None else None,
            "driver_version": parts[6],
            "power_limit_w": _f(parts[7]),
            "temperature_c": _f(parts[8]),
            "hostname": platform.node(),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


class NvidiaSmiMonitor:
    """Background nvidia-smi poller for GPU utilization, memory, power, and temperature."""

    def __init__(self, gpu_index: int = 0, interval_s: float = 0.25) -> None:
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def start(self) -> None:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.summarize()

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            f"--id={visible_gpu_id(self.gpu_index)}",
            "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=False)
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 4:
                        row: dict[str, float] = {"t": time.monotonic()}
                        for key, raw in zip(
                            ("memory_used_mib", "gpu_util_pct", "power_w", "temp_c"),
                            parts[:4],
                        ):
                            try:
                                row[key] = float(raw)
                            except ValueError:
                                pass
                        self.samples.append(row)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summarize(self) -> dict[str, Any]:
        if not self.samples:
            return {"n_polls": 0}

        def _vals(k: str) -> list[float]:
            return [s[k] for s in self.samples if k in s]

        mem = _vals("memory_used_mib")
        util = _vals("gpu_util_pct")
        pwr = _vals("power_w")
        tmp = _vals("temp_c")
        return {
            "n_polls": len(self.samples),
            "peak_memory_mib": max(mem) if mem else None,
            "peak_memory_gb": round(max(mem) / 1024.0, 4) if mem else None,
            "mean_gpu_util_pct": round(statistics.fmean(util), 2) if util else None,
            "max_gpu_util_pct": round(max(util), 2) if util else None,
            "mean_power_w": round(statistics.fmean(pwr), 2) if pwr else None,
            "max_power_w": round(max(pwr), 2) if pwr else None,
            "max_temp_c": round(max(tmp), 1) if tmp else None,
        }


def configure_torch_precision(precision: str) -> dict[str, Any]:
    """Configure PyTorch CUDA matmul / TF32 precision mode.

    - fp32: strict IEEE FP32 matrix products (TF32 disabled)
    - mixed: TF32 enabled (adapters may additionally use bf16/fp16 autocast)
    """
    import torch

    if precision not in ("fp32", "mixed"):
        raise ValueError(f"Unsupported precision mode: {precision!r} (expected 'fp32' or 'mixed')")

    if precision == "fp32":
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_float32_matmul_precision("high")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    return {
        "precision": precision,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)
        if torch.cuda.is_available()
        else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)
        if torch.cuda.is_available()
        else None,
    }


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return math.nan
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def summarize_trials(
    trials: list[dict[str, Any]],
    total_vram_gb: float | None = None,
) -> dict[str, Any]:
    """Compute descriptive and inferential statistics over timed sampling trials.

    Each trial dict must contain:
      - batch_size: int (requested batch size)
      - n_samples: int (attempts produced in this batch)
      - wall_seconds: float (CUDA-synchronized batch duration)
      - peak_alloc_gb: float | None
      - peak_reserved_gb: float | None
    """
    if not trials:
        raise ValueError("Cannot summarize empty trial list")

    wall = [float(t["wall_seconds"]) for t in trials]
    n_samples = [int(t["n_samples"]) for t in trials]
    total_samples = sum(n_samples)
    total_wall = sum(wall)

    sec_per_1000_each = [1000.0 * w / n for w, n in zip(wall, n_samples) if n > 0]
    throughput_each = [n / w for w, n in zip(wall, n_samples) if w > 0]

    n = len(wall)
    wall_sorted = sorted(wall)
    s1k_sorted = sorted(sec_per_1000_each)

    wall_mean = statistics.fmean(wall)
    wall_std = statistics.stdev(wall) if n >= 2 else 0.0
    s1k_mean = statistics.fmean(sec_per_1000_each)
    s1k_std = statistics.stdev(sec_per_1000_each) if n >= 2 else 0.0
    s1k_se = s1k_std / math.sqrt(n) if n >= 2 else 0.0
    # 95% normal/t-like half-width (conservative small-sample multiplier when n < 30)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(
        n, 1.96
    )
    s1k_ci95_half = t_crit * s1k_se if n >= 2 else None

    thr_mean = statistics.fmean(throughput_each)
    thr_std = statistics.stdev(throughput_each) if n >= 2 else 0.0

    allocs = [float(t["peak_alloc_gb"]) for t in trials if t.get("peak_alloc_gb") is not None]
    resvs = [float(t["peak_reserved_gb"]) for t in trials if t.get("peak_reserved_gb") is not None]
    peak_alloc_gb = max(allocs) if allocs else None
    peak_reserved_gb = max(resvs) if resvs else None
    vram_pct = (
        round(100.0 * peak_reserved_gb / total_vram_gb, 2)
        if (peak_reserved_gb is not None and total_vram_gb and total_vram_gb > 0)
        else None
    )

    return {
        "n_trials": n,
        "batch_size": int(trials[0]["batch_size"]),
        "total_samples": total_samples,
        "total_sampling_seconds": round(total_wall, 6),
        "batch_seconds_mean": round(wall_mean, 6),
        "batch_seconds_std": round(wall_std, 6),
        "batch_seconds_median": round(statistics.median(wall_sorted), 6),
        "batch_seconds_min": round(wall_sorted[0], 6),
        "batch_seconds_max": round(wall_sorted[-1], 6),
        "batch_seconds_p95": round(_percentile(wall_sorted, 0.95), 6),
        "batch_seconds_iqr": round(_percentile(wall_sorted, 0.75) - _percentile(wall_sorted, 0.25), 6),
        "batch_seconds_cv_pct": round(100.0 * wall_std / wall_mean, 3) if wall_mean > 0 else 0.0,
        "seconds_per_1000_pooled": round(1000.0 * total_wall / total_samples, 6) if total_samples > 0 else None,
        "seconds_per_1000_mean": round(s1k_mean, 6),
        "seconds_per_1000_std": round(s1k_std, 6),
        "seconds_per_1000_ci95_half": round(s1k_ci95_half, 6) if s1k_ci95_half is not None else None,
        "seconds_per_1000_median": round(statistics.median(s1k_sorted), 6),
        "seconds_per_1000_min": round(s1k_sorted[0], 6),
        "seconds_per_1000_max": round(s1k_sorted[-1], 6),
        "seconds_per_1000_p95": round(_percentile(s1k_sorted, 0.95), 6),
        "samples_per_second_mean": round(thr_mean, 4),
        "samples_per_second_std": round(thr_std, 4),
        "peak_alloc_gb": round(peak_alloc_gb, 4) if peak_alloc_gb is not None else None,
        "peak_reserved_gb": round(peak_reserved_gb, 4) if peak_reserved_gb is not None else None,
        "vram_utilization_pct": vram_pct,
    }


@dataclass
class ProbeRecord:
    batch_size: int
    ok: bool
    oom: bool
    reason: str | None = None
    wall_seconds: float | None = None
    load_seconds: float | None = None
    peak_alloc_gb: float | None = None
    peak_reserved_gb: float | None = None
    nvidia_smi_peak_gb: float | None = None
    samples_per_second: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResult:
    max_batch_size: int | None
    recommended_batch_size: int | None
    safety_factor: float
    vram_cap_fraction: float
    min_bs: int
    max_bs: int
    granularity: int
    probes: list[ProbeRecord] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["probes"] = [p.to_dict() for p in self.probes]
        return d


def build_worker_env(gpu_index: int = 0, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a clean subprocess environment pinned to one GPU."""
    env = os.environ.copy()
    # Respect an existing single-device CUDA_VISIBLE_DEVICES if already pinned,
    # otherwise explicitly pin to gpu_index.
    if "CUDA_VISIBLE_DEVICES" not in env or "," in env["CUDA_VISIBLE_DEVICES"]:
        env["CUDA_VISIBLE_DEVICES"] = visible_gpu_id(gpu_index)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    env["PYTHONUNBUFFERED"] = "1"
    for key, value in (extra_env or {}).items():
        # Search paths from the catalog go in front of the inherited ones.
        env[key] = (
            f"{value}:{env[key]}"
            if key in ("PYTHONPATH", "LD_LIBRARY_PATH") and env.get(key)
            else value
        )
    return env
