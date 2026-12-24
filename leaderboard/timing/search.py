"""Subprocess-isolated max-batch-size finder (exponential ramp + binary search)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from protocol import (
    WORKER_RESULT_PREFIX,
    ProbeRecord,
    SearchResult,
    build_worker_env,
    is_oom_error,
)

WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"


def parse_worker_output(stdout: str) -> dict[str, Any] | None:
    """Extract the last WORKER_RESULT: JSON object emitted by worker.py."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(WORKER_RESULT_PREFIX):
            raw = line[len(WORKER_RESULT_PREFIX) :].strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return None
    return None


def invoke_worker(
    *,
    python_exe: str,
    mode: str,
    adapter: str,
    adapter_args: dict[str, Any],
    batch_size: int,
    precision: str,
    gpu_index: int = 0,
    seed: int = 42,
    warmup: int = 1,
    trials: int = 5,
    min_samples: int = 0,
    max_total_seconds: float = 0.0,
    vram_cap_fraction: float | None = 0.95,
    timeout_s: int = 600,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any] | None, str, str]:
    """Run worker.py in a fresh subprocess and return (returncode, parsed_json, stdout, stderr)."""
    cmd = [
        python_exe,
        str(WORKER_SCRIPT),
        "--mode",
        mode,
        "--adapter",
        adapter,
        "--adapter-args-json",
        json.dumps(adapter_args),
        "--batch-size",
        str(batch_size),
        "--precision",
        precision,
        "--gpu-index",
        "0",  # build_worker_env leaves the worker one visible GPU
        "--seed",
        str(seed),
        "--warmup",
        str(warmup),
        "--trials",
        str(trials),
        "--min-samples",
        str(min_samples),
        "--max-total-seconds",
        str(max_total_seconds),
    ]
    if vram_cap_fraction is not None:
        cmd.extend(["--vram-cap-fraction", str(vram_cap_fraction)])

    env = build_worker_env(gpu_index=gpu_index, extra_env=extra_env)
    # The worker gets its own process group, cleared once it returns or times out, so that the processes it
    # started cannot keep GPU memory through the next probe.
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_group(proc.pid)
        stdout, stderr = proc.communicate()
        return -1, {"ok": False, "oom": False, "error": f"TimeoutExpired after {timeout_s}s"}, stdout, stderr
    finally:
        _kill_group(proc.pid)
    return proc.returncode, parse_worker_output(stdout), stdout, stderr


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def probe_batch_size(
    *,
    python_exe: str,
    adapter: str,
    adapter_args: dict[str, Any],
    batch_size: int,
    precision: str,
    gpu_index: int = 0,
    seed: int = 42,
    vram_cap_fraction: float = 0.95,
    timeout_s: int = 300,
    extra_env: dict[str, str] | None = None,
) -> ProbeRecord:
    """Probe whether `batch_size` fits cleanly in GPU VRAM in an isolated subprocess."""
    rc, data, stdout, stderr = invoke_worker(
        python_exe=python_exe,
        mode="probe",
        adapter=adapter,
        adapter_args=adapter_args,
        batch_size=batch_size,
        precision=precision,
        gpu_index=gpu_index,
        seed=seed,
        vram_cap_fraction=vram_cap_fraction,
        timeout_s=timeout_s,
        extra_env=extra_env,
    )

    if data is not None and data.get("ok") and rc == 0:
        smi = data.get("nvidia_smi") or {}
        return ProbeRecord(
            batch_size=batch_size,
            ok=True,
            oom=False,
            wall_seconds=data.get("wall_seconds"),
            load_seconds=data.get("load_seconds"),
            peak_alloc_gb=data.get("peak_alloc_gb"),
            peak_reserved_gb=data.get("peak_reserved_gb"),
            nvidia_smi_peak_gb=smi.get("peak_memory_gb"),
            samples_per_second=data.get("samples_per_second"),
        )

    err_text = (data or {}).get("error") or (data or {}).get("reason") or stderr[-500:] or stdout[-500:]
    oom = bool((data or {}).get("oom")) or rc == 3 or is_oom_error(err_text, returncode=rc) or is_oom_error(stderr, returncode=rc)
    return ProbeRecord(
        batch_size=batch_size,
        ok=False,
        oom=oom,
        reason=(err_text or f"worker exited with rc={rc}").strip()[:400],
        wall_seconds=(data or {}).get("wall_seconds"),
        load_seconds=(data or {}).get("load_seconds"),
        peak_alloc_gb=(data or {}).get("peak_alloc_gb"),
        peak_reserved_gb=(data or {}).get("peak_reserved_gb"),
        nvidia_smi_peak_gb=((data or {}).get("nvidia_smi") or {}).get("peak_memory_gb"),
    )


def find_max_batch_size(
    *,
    python_exe: str,
    adapter: str,
    adapter_args: dict[str, Any],
    precision: str,
    min_bs: int = 1,
    start_bs: int | None = None,
    max_bs: int = 4096,
    granularity: int = 1,
    rel_tol: float = 0.05,
    safety_factor: float = 0.95,
    vram_cap_fraction: float = 0.95,
    plateau_pct: float | None = None,
    gpu_index: int = 0,
    seed: int = 42,
    timeout_s: int = 300,
    extra_env: dict[str, str] | None = None,
    probe_fn=None,
    verbose: bool = True,
) -> SearchResult:
    """Find the largest batch size that fits in GPU VRAM via exponential ramp + binary search.

    Args:
      min_bs: lower bound batch size (default 1).
      start_bs: initial probe size (defaults to min_bs). If start_bs OOMs, backs off down to min_bs.
      max_bs: upper cap on batch size search.
      granularity: snap/stop step size (e.g. 1 for exact, 8 for multiples of 8).
      rel_tol: stop binary search once (hi - lo) <= max(granularity, int(lo * rel_tol)).
      safety_factor: recommended_batch_size = max(min_bs, int(max_bs_found * safety_factor)).
      vram_cap_fraction: reject probes whose peak VRAM exceeds this fraction of total GPU memory.
      probe_fn: optional callable(batch_size) -> ProbeRecord for unit testing.
    """
    if min_bs < 1:
        raise ValueError("min_bs must be >= 1")
    if max_bs < min_bs:
        raise ValueError("max_bs must be >= min_bs")
    granularity = max(1, int(granularity))

    probes: list[ProbeRecord] = []
    seen: dict[int, ProbeRecord] = {}

    def _run_probe(bs: int) -> ProbeRecord:
        if bs in seen:
            return seen[bs]
        if probe_fn is not None:
            rec = probe_fn(bs)
        else:
            rec = probe_batch_size(
                python_exe=python_exe,
                adapter=adapter,
                adapter_args=adapter_args,
                batch_size=bs,
                precision=precision,
                gpu_index=gpu_index,
                seed=seed,
                vram_cap_fraction=vram_cap_fraction,
                timeout_s=timeout_s,
                extra_env=extra_env,
            )
        probes.append(rec)
        seen[bs] = rec
        if verbose:
            status = "OK " if rec.ok else ("OOM" if rec.oom else "ERR")
            mem = f"alloc={rec.peak_alloc_gb:.2f}G resv={rec.peak_reserved_gb:.2f}G" if rec.peak_reserved_gb is not None else "mem=n/a"
            dt = f"{rec.wall_seconds:.2f}s" if rec.wall_seconds is not None else "n/a"
            extra = f" ({rec.reason[:80]})" if (not rec.ok and rec.reason) else ""
            print(f"  [probe] bs={bs:<6d} -> {status}  {mem}  time={dt}{extra}", file=sys.stderr, flush=True)
        return rec

    # Handle fixed batch_size (e.g. min_bs == max_bs)
    if min_bs == max_bs:
        rec = _run_probe(min_bs)
        if not rec.ok:
            return SearchResult(
                max_batch_size=None,
                recommended_batch_size=None,
                safety_factor=safety_factor,
                vram_cap_fraction=vram_cap_fraction,
                min_bs=min_bs,
                max_bs=max_bs,
                granularity=granularity,
                probes=probes,
                note=f"Fixed batch size {min_bs} failed: {rec.reason}",
            )
        return SearchResult(
            max_batch_size=min_bs,
            recommended_batch_size=min_bs,
            safety_factor=1.0,
            vram_cap_fraction=vram_cap_fraction,
            min_bs=min_bs,
            max_bs=max_bs,
            granularity=granularity,
            probes=probes,
            note="Fixed batch size (min_bs == max_bs)",
        )

    cur = min(max_bs, max(min_bs, start_bs if start_bs is not None else min_bs))
    lo_ok: int | None = None
    hi_fail: int | None = None

    # Step 1: If starting above min_bs and it OOMs, halve downwards until we find a working lower bound.
    rec = _run_probe(cur)
    if not rec.ok and not rec.oom:
        return SearchResult(
            max_batch_size=None,
            recommended_batch_size=None,
            safety_factor=safety_factor,
            vram_cap_fraction=vram_cap_fraction,
            min_bs=min_bs,
            max_bs=max_bs,
            granularity=granularity,
            probes=probes,
            note=f"Non-OOM error at bs={cur}: {rec.reason}",
        )

    if not rec.ok:
        hi_fail = cur
        while cur > min_bs:
            cur = max(min_bs, cur // 2)
            r = _run_probe(cur)
            if r.ok:
                lo_ok = cur
                break
            if not r.oom:
                return SearchResult(
                    max_batch_size=None,
                    recommended_batch_size=None,
                    safety_factor=safety_factor,
                    vram_cap_fraction=vram_cap_fraction,
                    min_bs=min_bs,
                    max_bs=max_bs,
                    granularity=granularity,
                    probes=probes,
                    note=f"Non-OOM error at bs={cur}: {r.reason}",
                )
            hi_fail = cur
        if lo_ok is None:
            return SearchResult(
                max_batch_size=None,
                recommended_batch_size=None,
                safety_factor=safety_factor,
                vram_cap_fraction=vram_cap_fraction,
                min_bs=min_bs,
                max_bs=max_bs,
                granularity=granularity,
                probes=probes,
                note=f"Model does not fit in GPU memory even at min_bs={min_bs}",
            )
    else:
        lo_ok = cur

    # Step 2: Exponential ramp upward from lo_ok until OOM, throughput plateau, or max_bs.
    plateau_stopped = False
    if hi_fail is None:
        prev_tps = seen[lo_ok].samples_per_second
        while lo_ok < max_bs:
            nxt = min(max_bs, lo_ok * 2)
            if nxt == lo_ok:
                break
            r = _run_probe(nxt)
            if r.ok:
                cur_tps = r.samples_per_second
                if (
                    plateau_pct is not None
                    and prev_tps is not None
                    and prev_tps > 0
                    and cur_tps is not None
                ):
                    gain_pct = 100.0 * (cur_tps - prev_tps) / prev_tps
                    if gain_pct < plateau_pct:
                        # Compute throughput saturated (or degraded due to stragglers);
                        # pick whichever of lo_ok / nxt had higher throughput and stop.
                        if cur_tps > prev_tps:
                            lo_ok = nxt
                        plateau_stopped = True
                        if verbose:
                            print(
                                f"  [probe] throughput plateau ({gain_pct:+.1f}% < {plateau_pct:.1f}%): "
                                f"stopping ramp at bs={lo_ok}",
                                file=sys.stderr,
                                flush=True,
                            )
                        break
                lo_ok = nxt
                prev_tps = cur_tps
            elif r.oom:
                hi_fail = nxt
                break
            else:
                return SearchResult(
                    max_batch_size=lo_ok,
                    recommended_batch_size=max(min_bs, int(lo_ok * safety_factor)),
                    safety_factor=safety_factor,
                    vram_cap_fraction=vram_cap_fraction,
                    min_bs=min_bs,
                    max_bs=max_bs,
                    granularity=granularity,
                    probes=probes,
                    note=f"Stopped ramp at bs={nxt} due to non-OOM error: {r.reason}",
                )

    # Step 3: Binary search on (lo_ok, hi_fail)
    note = None
    if plateau_stopped:
        note = f"Stopped ramp at throughput plateau (<{plateau_pct:.1f}% gain) at bs={lo_ok}"
    elif hi_fail is not None:
        while True:
            tol = max(granularity, int(lo_ok * rel_tol))
            if (hi_fail - lo_ok) <= tol:
                break
            mid = (lo_ok + hi_fail) // 2
            if granularity > 1:
                mid = (mid // granularity) * granularity
            if mid <= lo_ok or mid >= hi_fail:
                break
            r = _run_probe(mid)
            if r.ok:
                lo_ok = mid
            elif r.oom:
                hi_fail = mid
            else:
                note = f"Stopped binary search at bs={mid} due to non-OOM error: {r.reason}"
                break
    else:
        note = f"Reached max_bs cap ({max_bs}) without OOM"

    rec_bs = max(min_bs, int(lo_ok * safety_factor))
    if granularity > 1 and rec_bs >= granularity:
        rec_bs = max(min_bs, (rec_bs // granularity) * granularity)
    if rec_bs > lo_ok:
        rec_bs = lo_ok

    return SearchResult(
        max_batch_size=lo_ok,
        recommended_batch_size=rec_bs,
        safety_factor=safety_factor,
        vram_cap_fraction=vram_cap_fraction,
        min_bs=min_bs,
        max_bs=max_bs,
        granularity=granularity,
        probes=probes,
        note=note,
    )
