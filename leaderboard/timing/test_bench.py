import json
import sys
from pathlib import Path

import bench
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_data  # noqa: E402


def result(model_id, s_per_1000, batch_size, peak_alloc_gb, peak_smi_gb, status="ok"):
    summary = {
        "batch_size": batch_size,
        "seconds_per_1000_mean": s_per_1000,
        "peak_alloc_gb": peak_alloc_gb,
        "peak_nvidia_smi_gb": peak_smi_gb,
    }
    return {
        "model_id": model_id,
        "status": status,
        "gpu": {"name": "NVIDIA L4", "memory_total_gb": 22.5},
        "precision": "mixed",
        "max_bs_benchmark": {"summary": summary} if status == "ok" else {"ok": False},
    }


def test_report_writes_the_compute_json_the_board_reads(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    for rec in (
        result("torch_model", 360.004, 480, 1.1393, 1.4248),
        # JAX allocates outside torch, so the nvidia-smi peak stands in
        result("jax_model", 12.12, 3872, 0.0, 8.9326),
        result("broken_model", None, None, None, None, status="failed_search"),
    ):
        (results / f"{rec['model_id']}.json").write_text(json.dumps(rec))
    catalog = tmp_path / "models.yaml"
    catalog.write_text(yaml.safe_dump({"models": [
        {"id": "torch_model", "run_name": "torch_model__job_1"},
        {"id": "jax_model", "run_name": "jax_model__job_3"},
    ]}))
    compute = tmp_path / "compute.json"
    compute.write_text(json.dumps({"_comment": "kept", "other__job_2": {"gpu_seconds_per_1000": 1.0}}))

    assert bench.main(["--catalog", str(catalog), "report", "--results-dir", str(results), "--compute-json", str(compute)]) == 0

    written = json.loads(compute.read_text())
    assert written == {
        "_comment": bench.COMPUTE_COMMENT,
        "other__job_2": {"gpu_seconds_per_1000": 1.0},
        "torch_model__job_1": {"gpu": "NVIDIA L4", "gpu_seconds_per_1000": 360.0, "precision": "mixed", "batch_size": 480, "peak_vram_gb": 1.14},
        "jax_model__job_3": {"gpu": "NVIDIA L4", "gpu_seconds_per_1000": 12.12, "precision": "mixed", "batch_size": 3872, "peak_vram_gb": 8.93},
    }

    monkeypatch.setattr(build_data, "COMPUTE", compute)
    sub = {
        "n_attempts": 10_000,
        "model_name": "Fixture",
        "sample_source": "sampled_pretrained",
        "training_set": "mp-20",
        "structures_visibility": "anonymous",
        "run_name": "torch_model__job_1",
        "raw_sun_count": 1000,
        "raw_msun_count": 1000,
        "gpu_seconds_per_1000": 9999.0,
        "timing_gpu": "NVIDIA RTX 6000 Ada",
    }
    run = build_data.build_v2_run(sub, {}, {}, {})
    assert run["compute"] == {
        "gpu": "NVIDIA L4",
        "gpu_hours": 1.0,
        "precision": "mixed",
        "measured": True,
        "batch_size": 480,
        "peak_vram_gb": 1.14,
    }
    assert run["modes"]["raw"]["values"]["gpu_hours_per_sun"] == 0.5


def test_report_refuses_runs_without_a_run_name(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "torch_model.json").write_text(
        json.dumps(result("torch_model", 360.0, 480, 1.0, 1.0))
    )
    catalog = tmp_path / "models.yaml"
    catalog.write_text(yaml.safe_dump({"models": [{"id": "torch_model"}]}))
    compute = tmp_path / "compute.json"
    args = ["report", "--results-dir", str(results), "--compute-json", str(compute)]
    with pytest.raises(SystemExit, match="torch_model"):
        bench.main(["--catalog", str(catalog), *args])
    with pytest.raises(SystemExit, match="Catalog does not exist"):
        bench.main(["--catalog", str(tmp_path / "nope.yaml"), *args])
    assert not compute.exists()
