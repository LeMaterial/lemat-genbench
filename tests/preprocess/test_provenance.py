"""Offline checks for best-effort run metadata collection."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lemat_genbench.utils import provenance


@pytest.fixture
def metadata_sources(monkeypatch, tmp_path):
    monkeypatch.delenv("LEMAT_HULL_METHOD", raising=False)
    monkeypatch.setattr(provenance.platform, "python_version", lambda: "3.11.0")
    versions = Mock(side_effect=lambda package: f"version-of-{package}")
    monkeypatch.setattr(provenance.metadata, "version", versions)
    git = Mock(
        side_effect=[
            SimpleNamespace(stdout="abc123\n"),
            SimpleNamespace(stdout=" M tracked.py\n"),
        ]
    )
    monkeypatch.setattr(provenance.subprocess, "run", git)
    monkeypatch.setattr(provenance.os, "cpu_count", lambda: 8)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=Mock(return_value=True),
            device_count=Mock(return_value=2),
            get_device_name=Mock(side_effect=["GPU 0", "GPU 1"]),
        )
    )
    return SimpleNamespace(
        torch=torch,
        git=git,
        versions=versions,
        runner_path=tmp_path / "repository" / "scripts" / "run_benchmarks.py",
    )


def collect(sources, config=None):
    return provenance.collect_provenance(
        {} if config is None else config,
        runner_path=sources.runner_path,
        torch_module=sources.torch,
    )


def test_provenance_fields_and_config_snapshot(metadata_sources, monkeypatch):
    monkeypatch.setenv("LEMAT_HULL_METHOD", "lp")
    config = {
        "version": "1.0.0",
        "preprocessor_config": {"relaxation_config": {"steps": 50}},
        "fingerprint_method": "structure-matcher",
        "novelty_settings": {"tolerance": 0.1},
    }
    original = deepcopy(config)
    record = collect(metadata_sources, config)
    assert set(record) == {
        "config",
        "environment_variables",
        "versions",
        "git_commit",
        "git_dirty",
        "hardware",
    }
    assert record["config"] == config == original
    config["preprocessor_config"]["relaxation_config"]["steps"] = 100
    assert record["config"] == original
    assert record["environment_variables"] == {"LEMAT_HULL_METHOD": "lp"}
    packages = {
        "lemat-genbench",
        "torch",
        "numpy",
        "scipy",
        "pymatgen",
        "ase",
        "datasets",
        "material-hasher",
        "orb-models",
        "mace-torch",
        "fairchem-core",
    }
    assert record["versions"] == {
        "python": "3.11.0",
        **{package: f"version-of-{package}" for package in packages},
    }
    assert {
        call.args[0] for call in metadata_sources.versions.call_args_list
    } == packages
    assert record["git_commit"] == "abc123"
    assert record["git_dirty"] is True
    assert record["hardware"] == {"gpu_names": ["GPU 0", "GPU 1"], "cpu_count": 8}
    for call in metadata_sources.git.call_args_list:
        assert call.kwargs["cwd"] == metadata_sources.runner_path.parent.parent
        assert 0 < call.kwargs["timeout"] <= 5
    assert metadata_sources.git.call_args_list[0].args[0][-2:] == ["rev-parse", "HEAD"]
    assert metadata_sources.git.call_args_list[1].args[0][-3:] == [
        "status",
        "--porcelain",
        "--untracked-files=no",
    ]
    json.dumps(record, allow_nan=False)


def test_absent_environment_cuda_and_clean_git(metadata_sources):
    metadata_sources.torch.cuda.is_available.return_value = False
    metadata_sources.git.side_effect = [
        SimpleNamespace(stdout="abc123\n"),
        SimpleNamespace(stdout=""),
    ]
    record = collect(metadata_sources)
    assert record["environment_variables"] == {}
    assert record["hardware"]["gpu_names"] == []
    assert record["git_dirty"] is False
    metadata_sources.torch.cuda.device_count.assert_not_called()
    metadata_sources.torch.cuda.get_device_name.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        provenance.metadata.PackageNotFoundError("orb-models"),
        RuntimeError("metadata unavailable"),
    ],
)
def test_version_failure_is_local(metadata_sources, error):
    def version(package):
        if package == "orb-models":
            raise error
        return "1.0"

    metadata_sources.versions.side_effect = version
    record = collect(metadata_sources)
    assert record["versions"]["orb-models"] is None
    assert record["versions"]["torch"] == "1.0"
    assert record["git_commit"] == "abc123"
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("git"),
        subprocess.CalledProcessError(128, "git"),
        subprocess.TimeoutExpired("git", 5),
    ],
)
def test_git_failure_does_not_stop_collection(metadata_sources, error):
    metadata_sources.git.side_effect = error
    record = collect(metadata_sources)
    assert record["git_commit"] is None
    assert record["git_dirty"] is None
    assert record["hardware"]["cpu_count"] == 8
    json.dumps(record, allow_nan=False)


def test_git_status_failure_preserves_commit(metadata_sources):
    metadata_sources.git.side_effect = [
        SimpleNamespace(stdout="abc123\n"),
        subprocess.CalledProcessError(128, "git"),
    ]
    record = collect(metadata_sources)
    assert record["git_commit"] == "abc123"
    assert record["git_dirty"] is None


@pytest.mark.parametrize("query", ["is_available", "device_count", "get_device_name"])
def test_gpu_failure_preserves_cpu_and_other_fields(metadata_sources, query):
    getattr(metadata_sources.torch.cuda, query).side_effect = RuntimeError(
        "CUDA unavailable"
    )
    record = collect(metadata_sources)
    assert record["hardware"] == {"gpu_names": None, "cpu_count": 8}
    assert record["git_commit"] == "abc123"
    json.dumps(record, allow_nan=False)


def test_cpu_and_python_query_failures(metadata_sources, monkeypatch):
    monkeypatch.setattr(
        provenance.os, "cpu_count", Mock(side_effect=OSError("unavailable"))
    )
    monkeypatch.setattr(
        provenance.platform,
        "python_version",
        Mock(side_effect=RuntimeError("unavailable")),
    )
    record = collect(metadata_sources)
    assert record["hardware"]["cpu_count"] is None
    assert record["hardware"]["gpu_names"] == ["GPU 0", "GPU 1"]
    assert record["versions"]["python"] is None
    assert record["versions"]["numpy"] is not None
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), Path("unsupported")])
def test_non_json_config_cannot_stop_run(metadata_sources, value):
    config = {"value": value}
    record = collect(metadata_sources, config)
    assert record["config"] is None
    assert config["value"] is value
    assert record["git_commit"] == "abc123"
    json.dumps(record, allow_nan=False)
