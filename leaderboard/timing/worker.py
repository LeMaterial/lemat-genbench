#!/usr/bin/env python3
"""Isolated GPU worker executed inside a model's Python environment.

Runs either:
  - --mode probe: load model, run one batch of size B, check OOM & peak VRAM
  - --mode benchmark: load model, run W warmups, run T timed trials with CUDA sync
    and optional nvidia-smi telemetry

Emits a single machine-readable line prefixed with WORKER_RESULT: to stdout.
Exit codes:
  0: success
  3: CUDA / host Out Of Memory
  1: other error (missing dependency, bad config, runtime failure)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from typing import Any

from adapters.base import resolve_adapter_class
from protocol import (
    WORKER_RESULT_PREFIX,
    NvidiaSmiMonitor,
    configure_torch_precision,
    is_oom_error,
    query_nvidia_smi,
    summarize_trials,
    utc_now_iso,
)


def _emit(payload: dict[str, Any]) -> None:
    print(f"{WORKER_RESULT_PREFIX}{json.dumps(payload)}", flush=True)


def _cuda_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "torch_version": torch.__version__}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_name": props.name,
        "total_vram_gb": round(props.total_memory / (1024**3), 4),
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
    }


def _sync_and_mem(device: str) -> tuple[float | None, float | None]:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        alloc = torch.cuda.max_memory_allocated() / (1024**3)
        resv = torch.cuda.max_memory_reserved() / (1024**3)
        return round(alloc, 4), round(resv, 4)
    return None, None


def _reset_mem(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def run_worker(args: argparse.Namespace) -> int:
    import torch

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        _emit({"ok": False, "oom": False, "error": "CUDA requested but torch.cuda.is_available() is False"})
        return 1

    precision_info = configure_torch_precision(args.precision)
    cuda_info = _cuda_info()
    smi_before = query_nvidia_smi(args.gpu_index)
    total_vram_gb = cuda_info.get("total_vram_gb") or smi_before.get("memory_total_gb")

    adapter_args = json.loads(args.adapter_args_json) if args.adapter_args_json else {}
    adapter_cls = resolve_adapter_class(args.adapter)
    adapter = adapter_cls(config=adapter_args, device=device, precision=args.precision)

    monitor = NvidiaSmiMonitor(gpu_index=args.gpu_index, interval_s=0.25) if args.monitor_smi else None

    try:
        # 1. Load model (excluded from sampling time)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t_load0 = time.perf_counter()
        model_meta = adapter.load() or {}
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        load_seconds = time.perf_counter() - t_load0
        load_alloc_gb, load_resv_gb = _sync_and_mem(device)

        if args.mode == "probe":
            if monitor is not None:
                monitor.start()
            _reset_mem(device)
            t0 = time.perf_counter()
            n_produced = int(adapter.sample_batch(args.batch_size, args.seed))
            peak_alloc_gb, peak_resv_gb = _sync_and_mem(device)
            wall_s = time.perf_counter() - t0
            smi_stats = monitor.stop() if monitor is not None else {}

            # Guard against silent CPU fallbacks when CUDA was requested.
            # Allow non-PyTorch GPU backends (e.g. JAX/XLA) if nvidia-smi observed GPU memory usage.
            smi_peak_gb = smi_stats.get("peak_memory_gb")
            if (
                device.startswith("cuda")
                and args.adapter != "generic_command"
                and (peak_resv_gb is None or peak_resv_gb <= 0.0)
                and (load_resv_gb is None or load_resv_gb <= 0.0)
                and (smi_peak_gb is None or smi_peak_gb < 0.05)
            ):
                _emit(
                    {
                        "ok": False,
                        "oom": False,
                        "mode": "probe",
                        "batch_size": args.batch_size,
                        "error": (
                            "Silent CPU fallback detected: 0.0 GB CUDA memory allocated during "
                            "model load and sampling on GPU."
                        ),
                    }
                )
                return 1

            # Check optional VRAM ceiling (guards against silent unified-memory paging on consumer RTX GPUs)
            vram_cap_gb = (
                args.vram_cap_fraction * total_vram_gb
                if (args.vram_cap_fraction is not None and total_vram_gb)
                else None
            )
            exceeded_cap = False
            cap_reason = None
            if vram_cap_gb is not None:
                if peak_resv_gb is not None and peak_resv_gb > vram_cap_gb:
                    exceeded_cap = True
                    cap_reason = (
                        f"peak_reserved_gb ({peak_resv_gb:.3f}) exceeded vram_cap ({vram_cap_gb:.3f} GB, "
                        f"{args.vram_cap_fraction:.0%} of {total_vram_gb:.2f} GB)"
                    )
                elif smi_peak_gb is not None and smi_peak_gb > vram_cap_gb:
                    exceeded_cap = True
                    cap_reason = (
                        f"nvidia_smi peak ({smi_peak_gb:.3f}) exceeded vram_cap ({vram_cap_gb:.3f} GB)"
                    )

            payload = {
                "ok": not exceeded_cap,
                "oom": exceeded_cap,
                "reason": cap_reason,
                "mode": "probe",
                "batch_size": args.batch_size,
                "n_samples": n_produced,
                "load_seconds": round(load_seconds, 6),
                "wall_seconds": round(wall_s, 6),
                "samples_per_second": round(n_produced / wall_s, 4) if wall_s > 0 else None,
                "peak_alloc_gb": peak_alloc_gb,
                "peak_reserved_gb": peak_resv_gb,
                "nvidia_smi": smi_stats,
                "cuda": cuda_info,
                "precision": precision_info,
                "model_meta": model_meta,
            }
            _emit(payload)
            return 3 if exceeded_cap else 0

        # 2. Benchmark mode: warmup + timed trials
        warmup_seconds_list: list[float] = []
        for w in range(args.warmup):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            tw0 = time.perf_counter()
            adapter.sample_batch(args.batch_size, args.seed + w)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            warmup_seconds_list.append(round(time.perf_counter() - tw0, 6))

        if monitor is not None:
            monitor.start()

        trials: list[dict[str, Any]] = []
        total_samples = 0
        trial_idx = 0
        while trial_idx < args.trials or (args.min_samples > 0 and total_samples < args.min_samples):
            trial_seed = args.seed + 1000 + trial_idx
            _reset_mem(device)
            t0 = time.perf_counter()
            n_produced = int(adapter.sample_batch(args.batch_size, trial_seed))
            peak_alloc_gb, peak_resv_gb = _sync_and_mem(device)
            wall_s = time.perf_counter() - t0
            total_samples += n_produced
            trials.append(
                {
                    "trial": trial_idx,
                    "seed": trial_seed,
                    "batch_size": args.batch_size,
                    "n_samples": n_produced,
                    "wall_seconds": round(wall_s, 6),
                    "seconds_per_1000": round(1000.0 * wall_s / n_produced, 6) if n_produced > 0 else None,
                    "samples_per_second": round(n_produced / wall_s, 4) if wall_s > 0 else None,
                    "peak_alloc_gb": peak_alloc_gb,
                    "peak_reserved_gb": peak_resv_gb,
                }
            )
            trial_idx += 1
            if args.max_total_seconds > 0 and sum(t["wall_seconds"] for t in trials) >= args.max_total_seconds:
                if trial_idx >= args.trials:
                    break

        smi_stats = monitor.stop() if monitor is not None else {}
        summary = summarize_trials(trials, total_vram_gb=total_vram_gb)
        if smi_stats.get("peak_memory_gb") is not None:
            summary["peak_nvidia_smi_gb"] = smi_stats["peak_memory_gb"]

        payload = {
            "ok": True,
            "oom": False,
            "mode": "benchmark",
            "timestamp_utc": utc_now_iso(),
            "batch_size": args.batch_size,
            "load_seconds": round(load_seconds, 6),
            "load_peak_alloc_gb": load_alloc_gb,
            "load_peak_reserved_gb": load_resv_gb,
            "warmup_batches": args.warmup,
            "warmup_seconds": round(sum(warmup_seconds_list), 6),
            "warmup_each_seconds": warmup_seconds_list,
            "trials": trials,
            "summary": summary,
            "nvidia_smi": smi_stats,
            "smi_before": smi_before,
            "cuda": cuda_info,
            "precision": precision_info,
            "model_meta": model_meta,
        }
        _emit(payload)
        return 0

    except Exception as exc:
        if monitor is not None:
            monitor.stop()
        tb = traceback.format_exc()
        oom = isinstance(exc, torch.cuda.OutOfMemoryError) or is_oom_error(str(exc)) or is_oom_error(tb)
        _emit(
            {
                "ok": False,
                "oom": oom,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback_tail": tb[-1500:],
                "batch_size": args.batch_size,
                "mode": args.mode,
            }
        )
        return 3 if oom else 1
    finally:
        try:
            adapter.cleanup()
        except Exception:
            pass
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated GPU timing worker")
    parser.add_argument("--mode", choices=("probe", "benchmark"), required=True)
    parser.add_argument("--adapter", required=True, help="Adapter name or module:Class")
    parser.add_argument("--adapter-args-json", default="{}", help="JSON dict of adapter config")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--precision", choices=("fp32", "mixed"), default="fp32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--min-samples", type=int, default=0)
    parser.add_argument("--max-total-seconds", type=float, default=0.0)
    parser.add_argument("--vram-cap-fraction", type=float, default=0.95)
    parser.add_argument("--no-monitor-smi", dest="monitor_smi", action="store_false")
    parser.set_defaults(monitor_smi=True)
    args = parser.parse_args(argv)
    return run_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
