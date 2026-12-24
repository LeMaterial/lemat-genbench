#!/usr/bin/env python3
"""Unified-GPU compute benchmarking CLI for LeMat-GenBench leaderboard models.

Subcommands:
  list    List all models in the catalog and their provenance/readiness status.
  search  Find the maximum batch size that fits on the target GPU.
  run     Find max batch size (or use explicit --batch-size), sample with warmup
          and repeated trials, record full statistics and telemetry to JSON.
  report  Aggregate all JSON results in an output directory into REPORT.md,
          summary.csv, and summary.json; with --compute-json, also write the
          leaderboard's compute.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from protocol import is_oom_error, query_nvidia_smi, utc_now_iso
from search import find_max_batch_size, invoke_worker

DEFAULT_CATALOG = Path(__file__).resolve().parent / "models.yaml"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "local" / "timing"
COMPUTE_COMMENT = (
    "Sampling compute by run_name, written by leaderboard/timing/bench.py report. "
    "gpu_seconds_per_1000: mean seconds to sample 1,000 structures over the timed trials at batch_size, "
    "on one GPU, model load and warmup excluded. "
    "peak_vram_gb: peak torch.cuda.max_memory_allocated while sampling, in GB "
    "(nvidia-smi peak GPU memory for backends PyTorch does not see, such as JAX/XLA)."
)


def load_catalog(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Catalog does not exist: {path}")
    return yaml.safe_load(path.read_text("utf-8")) or {"models": []}


def find_model_entry(catalog: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    for entry in catalog.get("models", []):
        if entry.get("id") == model_id:
            return entry
    return None


def _run_benchmark_with_backoff(
    *,
    python_exe: str,
    adapter: str,
    adapter_args: dict[str, Any],
    batch_size: int,
    min_bs: int,
    precision: str,
    gpu_index: int,
    seed: int,
    warmup: int,
    trials: int,
    min_samples: int,
    max_total_seconds: float,
    vram_cap_fraction: float,
    timeout_s: int,
    extra_env: dict[str, str] | None,
    max_backoffs: int = 3,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run timed benchmark at `batch_size`, backing off by 10% if multi-trial sampling OOMs."""
    backoffs: list[dict[str, Any]] = []
    cur_bs = batch_size

    for attempt in range(max_backoffs + 1):
        print(
            f"  [bench] bs={cur_bs} warmup={warmup} trials={trials} precision={precision} ...",
            file=sys.stderr,
            flush=True,
        )
        rc, data, stdout, stderr = invoke_worker(
            python_exe=python_exe,
            mode="benchmark",
            adapter=adapter,
            adapter_args=adapter_args,
            batch_size=cur_bs,
            precision=precision,
            gpu_index=gpu_index,
            seed=seed,
            warmup=warmup,
            trials=trials,
            min_samples=min_samples,
            max_total_seconds=max_total_seconds,
            vram_cap_fraction=vram_cap_fraction,
            timeout_s=timeout_s,
            extra_env=extra_env,
        )
        if data is not None and data.get("ok") and rc == 0:
            return data, backoffs

        err_text = (data or {}).get("error") or stderr[-800:] or stdout[-800:] or f"rc={rc}"
        oom = bool((data or {}).get("oom")) or rc == 3 or is_oom_error(err_text, returncode=rc)
        if oom and attempt < max_backoffs and cur_bs > min_bs:
            next_bs = max(min_bs, int(cur_bs * 0.9))
            if next_bs == cur_bs:
                next_bs = max(min_bs, cur_bs - 1)
            backoffs.append({"failed_bs": cur_bs, "next_bs": next_bs, "reason": err_text[:250]})
            print(
                f"  [bench] OOM at bs={cur_bs} during trials; backing off to bs={next_bs}",
                file=sys.stderr,
                flush=True,
            )
            cur_bs = next_bs
            continue

        return {
            "ok": False,
            "oom": oom,
            "batch_size": cur_bs,
            "error": err_text[:1000],
            "returncode": rc,
        }, backoffs

    return {"ok": False, "oom": True, "batch_size": cur_bs, "error": "exhausted OOM backoff retries"}, backoffs


def _resolve_run_spec(args: argparse.Namespace, catalog: dict[str, Any]) -> dict[str, Any]:
    entry = find_model_entry(catalog, args.model) or {}
    adapter = args.adapter or entry.get("adapter")
    if not adapter:
        raise SystemExit(
            f"Model {args.model!r} has no configured adapter yet. "
            "Pass --adapter (e.g., synthetic, hf_causal_lm, crystallm, chemeleon1, crystalflow, generic_command) "
            "or fill it in models.yaml."
        )

    adapter_args = dict(entry.get("adapter_args") or {})
    if args.adapter_args:
        adapter_args.update(json.loads(args.adapter_args))
    # Catalog paths are written under ${TIMING_ROOT}, the folder stage.sh fills.
    adapter_args = {
        k: os.path.expandvars(v) if isinstance(v, str) else v
        for k, v in adapter_args.items()
    }
    extra_env = {
        k: os.path.expandvars(str(v)) for k, v in (entry.get("env") or {}).items()
    }
    strings = [
        v for v in [*adapter_args.values(), *extra_env.values()] if isinstance(v, str)
    ]
    if unset := sorted(
        {name for v in strings for name in re.findall(r"\$\{(\w+)\}", v)}
    ):
        raise SystemExit(
            f"Set {', '.join(unset)}: the catalog entry for {args.model!r} uses it in its paths"
        )

    if args.precision == "auto":
        precision = entry.get("precision") or "fp32"
    else:
        precision = args.precision

    python_exe = args.python or entry.get("python") or sys.executable
    min_bs = args.min_bs if args.min_bs is not None else int(entry.get("min_batch_size", 1))
    max_bs = args.max_bs if args.max_bs is not None else int(entry.get("max_batch_cap", 4096))
    start_bs = args.start_bs if args.start_bs is not None else entry.get("start_batch_size")
    default_bs = entry.get("default_batch_size")
    if entry.get("supports_batching") is False and args.max_bs is None:
        max_bs = min_bs
    trials = getattr(args, "trials", None)

    return {
        "model_id": args.model,
        "entry": entry,
        "adapter": adapter,
        "adapter_args": adapter_args,
        "precision": precision,
        "python_exe": python_exe,
        "min_bs": min_bs,
        "start_bs": int(start_bs) if start_bs is not None else None,
        "max_bs": max_bs,
        "default_bs": int(default_bs) if isinstance(default_bs, int) else None,
        "extra_env": extra_env,
        "granularity": args.granularity or int(entry.get("granularity", 1)),
        "probe_timeout": args.probe_timeout or int(entry.get("probe_timeout", 600)),
        "trials": trials or int(entry.get("trials", 3)),
    }


def cmd_list(args: argparse.Namespace) -> int:
    catalog = load_catalog(Path(args.catalog))
    models = catalog.get("models", [])
    print(
        f"{'MODEL ID':38s} | {'SET':10s} | {'ADAPTER':15s} | {'PREC':5s} | {'DEF_BS':6s} | {'OLD s/1k':9s} | {'OLD GPU':12s} | {'PUBLIC'}"
    )
    print("-" * 122)
    for m in models:
        bt = m.get("baseline_timing") or {}
        old_s = f"{bt['gpu_seconds_per_1000']:.2f}" if bt.get("gpu_seconds_per_1000") is not None else "-"
        old_g = str(bt.get("timing_gpu") or "-")
        pub = "yes" if m.get("public_weights", True) else "private"
        def_bs = str(m.get("default_batch_size") if m.get("default_batch_size") is not None else "-")
        print(
            f"{m['id']:38s} | {str(m.get('training_set', '-')):10s} | {str(m.get('adapter') or 'unconfigured'):15s} | "
            f"{str(m.get('precision') or '-'):5s} | {def_bs:6s} | {old_s:9s} | {old_g:12s} | {pub}"
        )
    print(f"\nTotal models in catalog: {len(models)}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    catalog = load_catalog(Path(args.catalog))
    spec = _resolve_run_spec(args, catalog)
    gpu_info = query_nvidia_smi(args.gpu_index)
    print(
        f"Searching max batch size for {spec['model_id']} on {gpu_info.get('name', 'unknown GPU')} "
        f"({gpu_info.get('memory_total_gb', '?')} GB VRAM, precision={spec['precision']})",
        file=sys.stderr,
    )
    res = find_max_batch_size(
        python_exe=spec["python_exe"],
        adapter=spec["adapter"],
        adapter_args=spec["adapter_args"],
        precision=spec["precision"],
        min_bs=spec["min_bs"],
        start_bs=spec["start_bs"],
        max_bs=spec["max_bs"],
        granularity=spec["granularity"],
        rel_tol=args.rel_tol,
        safety_factor=args.safety_factor,
        vram_cap_fraction=args.vram_cap_fraction,
        plateau_pct=args.plateau_pct,
        gpu_index=args.gpu_index,
        seed=args.seed,
        timeout_s=spec["probe_timeout"],
        extra_env=spec["extra_env"],
    )
    print(json.dumps({"model_id": spec["model_id"], "gpu": gpu_info, "search": res.to_dict()}, indent=2))
    return 0 if res.max_batch_size is not None else 1


def cmd_run(args: argparse.Namespace) -> int:
    catalog = load_catalog(Path(args.catalog))
    spec = _resolve_run_spec(args, catalog)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = query_nvidia_smi(args.gpu_index)
    print(
        f"=== Benchmarking {spec['model_id']} on {gpu_info.get('name', 'unknown GPU')} "
        f"({gpu_info.get('memory_total_gb', '?')} GB, precision={spec['precision']}) ===",
        file=sys.stderr,
    )

    search_dict: dict[str, Any] | None = None
    if args.batch_size is not None:
        target_bs = args.batch_size
    else:
        sres = find_max_batch_size(
            python_exe=spec["python_exe"],
            adapter=spec["adapter"],
            adapter_args=spec["adapter_args"],
            precision=spec["precision"],
            min_bs=spec["min_bs"],
            start_bs=spec["start_bs"],
            max_bs=spec["max_bs"],
            granularity=spec["granularity"],
            rel_tol=args.rel_tol,
            safety_factor=args.safety_factor,
            vram_cap_fraction=args.vram_cap_fraction,
            plateau_pct=args.plateau_pct,
            gpu_index=args.gpu_index,
            seed=args.seed,
            timeout_s=spec["probe_timeout"],
            extra_env=spec["extra_env"],
        )
        search_dict = sres.to_dict()
        if sres.recommended_batch_size is None:
            record = {
                "schema_version": 1,
                "timestamp_utc": utc_now_iso(),
                "model_id": spec["model_id"],
                "model_name": spec["entry"].get("model_name", spec["model_id"]),
                "training_set": spec["entry"].get("training_set"),
                "status": "failed_search",
                "gpu": gpu_info,
                "precision": spec["precision"],
                "adapter": spec["adapter"],
                "adapter_args": spec["adapter_args"],
                "baseline_timing": spec["entry"].get("baseline_timing"),
                "search": search_dict,
                "max_bs_benchmark": None,
                "default_bs_benchmark": None,
            }
            out_path = out_dir / f"{spec['model_id']}.json"
            out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"Search failed for {spec['model_id']}; wrote {out_path}", file=sys.stderr)
            return 1
        target_bs = sres.recommended_batch_size

    bench_data, backoffs = _run_benchmark_with_backoff(
        python_exe=spec["python_exe"],
        adapter=spec["adapter"],
        adapter_args=spec["adapter_args"],
        batch_size=target_bs,
        min_bs=spec["min_bs"],
        precision=spec["precision"],
        gpu_index=args.gpu_index,
        seed=args.seed,
        warmup=args.warmup,
        trials=spec["trials"],
        min_samples=args.min_samples,
        max_total_seconds=args.max_total_seconds,
        vram_cap_fraction=args.vram_cap_fraction,
        timeout_s=args.bench_timeout,
        extra_env=spec["extra_env"],
    )

    default_bench: dict[str, Any] | None = None
    if args.also_default_bs and spec["default_bs"] is not None and spec["default_bs"] != bench_data.get("batch_size"):
        print(
            f"  [bench-default] also timing provenance default_batch_size={spec['default_bs']} ...",
            file=sys.stderr,
        )
        default_bench, _ = _run_benchmark_with_backoff(
            python_exe=spec["python_exe"],
            adapter=spec["adapter"],
            adapter_args=spec["adapter_args"],
            batch_size=spec["default_bs"],
            min_bs=1,
            precision=spec["precision"],
            gpu_index=args.gpu_index,
            seed=args.seed + 5000,
            warmup=args.warmup,
            trials=spec["trials"],
            min_samples=0,
            max_total_seconds=args.max_total_seconds,
            vram_cap_fraction=args.vram_cap_fraction,
            timeout_s=args.bench_timeout,
            extra_env=spec["extra_env"],
            max_backoffs=0,
        )

    status = "ok" if bench_data.get("ok") else "failed_benchmark"
    record = {
        "schema_version": 1,
        "timestamp_utc": utc_now_iso(),
        "model_id": spec["model_id"],
        "model_name": spec["entry"].get("model_name", spec["model_id"]),
        "training_set": spec["entry"].get("training_set"),
        "status": status,
        "gpu": gpu_info,
        "precision": spec["precision"],
        "adapter": spec["adapter"],
        "adapter_args": spec["adapter_args"],
        "python_exe": spec["python_exe"],
        "default_batch_size": spec["default_bs"],
        "baseline_timing": spec["entry"].get("baseline_timing"),
        "search": search_dict,
        "backoffs": backoffs,
        "max_bs_benchmark": bench_data,
        "default_bs_benchmark": default_bench,
    }

    out_path = out_dir / f"{spec['model_id']}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    if status == "ok":
        s = bench_data["summary"]
        print(
            f"DONE {spec['model_id']}: bs={s['batch_size']} | "
            f"s/1000={s['seconds_per_1000_mean']:.2f} +/- {s['seconds_per_1000_std']:.2f} "
            f"(median={s['seconds_per_1000_median']:.2f}, p95={s['seconds_per_1000_p95']:.2f}) | "
            f"throughput={s['samples_per_second_mean']:.2f} samples/s | "
            f"peak_vram={s['peak_reserved_gb']} GB ({s['vram_utilization_pct']}%) -> {out_path}",
            file=sys.stderr,
        )
        return 0

    print(f"FAILED {spec['model_id']}: {bench_data.get('error')} -> {out_path}", file=sys.stderr)
    return 1


def generate_report(results_dir: Path) -> dict[str, Any]:
    """Read all per-model result JSON files and write summary.json, summary.csv, REPORT.md."""
    files = sorted(
        p for p in results_dir.glob("*.json") if p.name not in ("summary.json",)
    )
    rows: list[dict[str, Any]] = []
    gpu_names: set[str] = set()

    for p in files:
        rec = json.loads(p.read_text("utf-8"))
        if "model_id" not in rec or "status" not in rec:
            continue
        gpu_name = (rec.get("gpu") or {}).get("name")
        if gpu_name:
            gpu_names.add(gpu_name)
        b = rec.get("max_bs_benchmark") or {}
        s = b.get("summary") or {}
        db = rec.get("default_bs_benchmark") or {}
        ds = db.get("summary") or {}
        search = rec.get("search") or {}
        bt = rec.get("baseline_timing") or {}

        s1k_mean = s.get("seconds_per_1000_mean")
        def_s1k = ds.get("seconds_per_1000_mean")
        speedup_vs_def = (
            round(def_s1k / s1k_mean, 3) if (def_s1k and s1k_mean and s1k_mean > 0) else None
        )
        old_s1k = bt.get("gpu_seconds_per_1000")
        old_a100 = bt.get("a100_est_seconds_per_1000")

        ok_probes = [
            pr for pr in (search.get("probes") or []) if pr.get("ok") and pr.get("samples_per_second")
        ]
        best_probe = max(ok_probes, key=lambda pr: pr["samples_per_second"]) if ok_probes else None

        rows.append(
            {
                "model_id": rec["model_id"],
                "model_name": rec.get("model_name") or rec["model_id"],
                "training_set": rec.get("training_set") or "",
                "status": rec["status"],
                "gpu": gpu_name or "",
                "gpu_vram_gb": (rec.get("gpu") or {}).get("memory_total_gb"),
                "precision": rec.get("precision") or "",
                "max_batch_size_probed": search.get("max_batch_size"),
                "best_probed_bs": best_probe["batch_size"] if best_probe else None,
                "best_probed_s_per_1000": round(1000.0 / best_probe["samples_per_second"], 3) if best_probe else None,
                "bench_batch_size": s.get("batch_size"),
                "default_batch_size": rec.get("default_batch_size"),
                "n_trials": s.get("n_trials"),
                "total_samples": s.get("total_samples"),
                "load_seconds": b.get("load_seconds"),
                "warmup_seconds": b.get("warmup_seconds"),
                "seconds_per_1000_mean": s1k_mean,
                "seconds_per_1000_std": s.get("seconds_per_1000_std"),
                "seconds_per_1000_ci95_half": s.get("seconds_per_1000_ci95_half"),
                "seconds_per_1000_median": s.get("seconds_per_1000_median"),
                "seconds_per_1000_p95": s.get("seconds_per_1000_p95"),
                "batch_cv_pct": s.get("batch_seconds_cv_pct"),
                "samples_per_second_mean": s.get("samples_per_second_mean"),
                "peak_alloc_gb": s.get("peak_alloc_gb"),
                "peak_reserved_gb": s.get("peak_reserved_gb"),
                "peak_nvidia_smi_gb": s.get("peak_nvidia_smi_gb"),
                "vram_utilization_pct": s.get("vram_utilization_pct"),
                "mean_gpu_util_pct": (b.get("nvidia_smi") or {}).get("mean_gpu_util_pct"),
                "mean_power_w": (b.get("nvidia_smi") or {}).get("mean_power_w"),
                "default_bs_s_per_1000": def_s1k,
                "speedup_vs_default_bs": speedup_vs_def,
                "old_gpu_seconds_per_1000": old_s1k,
                "old_timing_gpu": bt.get("timing_gpu") or "",
                "old_a100_est_s_per_1000": old_a100,
            }
        )

    rows.sort(
        key=lambda r: (
            0 if r["status"] == "ok" else 1,
            r["seconds_per_1000_mean"] if r["seconds_per_1000_mean"] is not None else float("inf"),
            r["model_id"],
        )
    )

    same_gpu = len(gpu_names) <= 1
    summary_payload = {
        "generated_utc": utc_now_iso(),
        "results_dir": str(results_dir),
        "gpus_observed": sorted(gpu_names),
        "single_gpu_verified": same_gpu,
        "n_models": len(rows),
        "n_ok": sum(1 for r in rows if r["status"] == "ok"),
        "rows": rows,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    if rows:
        csv_path = results_dir / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _fmt(v: Any, nd: int = 2) -> str:
        if v is None or v == "":
            return "—"
        if isinstance(v, float):
            return f"{v:.{nd}f}"
        return str(v)

    md_lines = [
        "# Unified-GPU Compute Benchmark Report",
        "",
        f"- Generated: `{summary_payload['generated_utc']}`",
        f"- GPU(s): {', '.join(sorted(gpu_names)) or 'none'} "
        f"({'single GPU verified' if same_gpu else 'WARNING: multiple GPUs mixed!'})",
        f"- Models completed: {summary_payload['n_ok']} / {summary_payload['n_models']}",
        "",
        "| Model | Set | Prec | Max BS | Def BS | s / 1000 (mean ± std) | Median | p95 | Samples/s | Peak VRAM (GB) | GPU Util % | Speedup vs Def BS | Old s/1000 (GPU) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] != "ok":
            md_lines.append(
                f"| {r['model_id']} | {r['training_set'] or '—'} | {r['precision']} | "
                f"{_fmt(r['max_batch_size_probed'], 0)} | {_fmt(r['default_batch_size'], 0)} | "
                f"FAILED ({r['status']}) | — | — | — | — | — | — | — |"
            )
            continue
        mean_std = f"{_fmt(r['seconds_per_1000_mean'])} ± {_fmt(r['seconds_per_1000_std'])}"
        vram_gb = r["peak_reserved_gb"]
        vram_pct = r["vram_utilization_pct"]
        if (vram_gb is None or vram_gb == 0) and r.get("peak_nvidia_smi_gb"):
            vram_gb = r["peak_nvidia_smi_gb"]
            total_gb = r.get("gpu_vram_gb")
            vram_pct = round(100.0 * vram_gb / total_gb, 1) if total_gb else vram_pct
        vram = f"{_fmt(vram_gb)} ({_fmt(vram_pct, 1)}%)" if vram_gb is not None else "—"
        old_str = (
            f"{_fmt(r['old_gpu_seconds_per_1000'])} ({r['old_timing_gpu']})"
            if r["old_gpu_seconds_per_1000"] is not None
            else "—"
        )
        spd = f"{_fmt(r['speedup_vs_default_bs'])}×" if r["speedup_vs_default_bs"] is not None else "—"
        md_lines.append(
            f"| {r['model_id']} | {r['training_set'] or '—'} | {r['precision']} | "
            f"{_fmt(r['bench_batch_size'], 0)} | {_fmt(r['default_batch_size'], 0)} | "
            f"{mean_std} | {_fmt(r['seconds_per_1000_median'])} | {_fmt(r['seconds_per_1000_p95'])} | "
            f"{_fmt(r['samples_per_second_mean'])} | {vram} | {_fmt(r['mean_gpu_util_pct'], 1)} | {spd} | {old_str} |"
        )

    md_lines.append("")
    (results_dir / "REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary_payload


def write_compute_json(rows: list[dict[str, Any]], catalog: dict[str, Any], path: Path) -> int:
    """Merge successful rows into the leaderboard's compute.json, keyed by the catalog's run_name."""
    rows = [
        r
        for r in rows
        if r["status"] == "ok" and r["seconds_per_1000_mean"] is not None
    ]
    # The board matches entries by run_name: one written under another key would be ignored without a word.
    names = {
        r["model_id"]: (find_model_entry(catalog, r["model_id"]) or {}).get("run_name")
        for r in rows
    }
    if missing := sorted(k for k, v in names.items() if not v):
        raise SystemExit(f"No run_name in the catalog for: {', '.join(missing)}")
    compute = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    compute["_comment"] = COMPUTE_COMMENT
    n = 0
    for r in rows:
        peak = r["peak_alloc_gb"] or r["peak_nvidia_smi_gb"]
        compute[names[r["model_id"]]] = {
            "gpu": r["gpu"],
            "gpu_seconds_per_1000": round(r["seconds_per_1000_mean"], 2),
            "precision": r["precision"],
            "batch_size": r["bench_batch_size"],
            "peak_vram_gb": round(peak, 2) if peak else None,
        }
        n += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compute, indent=2) + "\n", encoding="utf-8")
    return n


def cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        raise SystemExit(f"Results directory does not exist: {results_dir}")
    summary = generate_report(results_dir)
    if args.compute_json:
        n = write_compute_json(summary["rows"], load_catalog(Path(args.catalog)), Path(args.compute_json))
        print(f"Wrote {n} runs to {args.compute_json}", file=sys.stderr)
    print((results_dir / "REPORT.md").read_text("utf-8"))
    print(
        f"Wrote {results_dir / 'REPORT.md'}, {results_dir / 'summary.csv'}, and {results_dir / 'summary.json'} "
        f"({summary['n_ok']}/{summary['n_models']} OK).",
        file=sys.stderr,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LeMat-GenBench unified-GPU compute benchmark pipeline")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to models.yaml catalog")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List catalog models")
    p_list.set_defaults(func=cmd_list)

    def _add_common_exec_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True, help="Model ID (from models.yaml or custom name)")
        p.add_argument("--adapter", help="Override adapter name or module:Class")
        p.add_argument("--adapter-args", help="JSON dict merged into adapter_args")
        p.add_argument("--python", help="Path to Python executable in the model's virtualenv")
        p.add_argument("--precision", choices=("auto", "fp32", "mixed"), default="auto")
        p.add_argument("--gpu-index", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--min-bs", type=int, default=None)
        p.add_argument("--start-bs", type=int, default=None)
        p.add_argument("--max-bs", type=int, default=None)
        p.add_argument("--granularity", type=int, help="Batch size step granularity (default: catalog, else 1)")
        p.add_argument("--rel-tol", type=float, default=0.05, help="Relative binary search stop tolerance")
        p.add_argument("--safety-factor", type=float, default=0.95, help="Headroom multiplier on max_batch_size")
        p.add_argument("--vram-cap-fraction", type=float, default=0.95, help="Max fraction of total VRAM allowed")
        p.add_argument(
            "--plateau-pct",
            type=float,
            default=None,
            help="Optional early-stop threshold: halt exponential ramp once doubling BS improves samples/s by < pct%%",
        )
        p.add_argument(
            "--probe-timeout",
            type=int,
            help="Seconds per probe (default: catalog, else 600)",
        )

    p_search = sub.add_parser("search", help="Find max batch size for one model")
    _add_common_exec_args(p_search)
    p_search.set_defaults(func=cmd_search)

    p_run = sub.add_parser("run", help="Find max batch size and run timed sampling trials")
    _add_common_exec_args(p_run)
    p_run.add_argument("--batch-size", type=int, default=None, help="Skip search and benchmark this exact batch size")
    p_run.add_argument("--warmup", type=int, default=1, help="Number of warmup batches (excluded from timing)")
    p_run.add_argument("--trials", type=int, help="Number of timed sampling batches (default: catalog, else 3)")
    p_run.add_argument("--min-samples", type=int, default=0, help="Keep running trials until at least N samples are generated")
    p_run.add_argument("--max-total-seconds", type=float, default=0.0, help="Soft wall-clock cap after --trials are met")
    p_run.add_argument("--bench-timeout", type=int, default=4500)
    p_run.add_argument("--also-default-bs", action="store_true", help="Also time the provenance default_batch_size for comparison")
    p_run.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for output JSON results")
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="Generate Markdown/CSV/JSON comparison report")
    p_rep.add_argument("--results-dir", default=str(DEFAULT_OUT_DIR))
    p_rep.add_argument(
        "--compute-json",
        help="Also merge successful runs into this compute.json (the board reads leaderboard/local/compute.json)",
    )
    p_rep.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
