"""Collect run metadata without importing models or changing benchmark inputs."""

import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path


def _capture(read):
    """Return a detached JSON value, or None if collection or encoding fails."""
    try:
        return json.loads(json.dumps(read(), allow_nan=False))
    except Exception:
        return None


def collect_provenance(config: dict, *, runner_path: str | Path, torch_module) -> dict:
    """Describe a run without allowing metadata failures to stop it.

    Parameters
    ----------
    config : dict
        Loaded benchmark configuration after the runner's CLI overrides.
    runner_path : str or Path
        Runner script path, used to locate its repository independently of cwd.
    torch_module : module
        Torch already imported by the runner, used only to query CUDA hardware.

    Returns
    -------
    dict
        JSON-serialisable configuration, environment, versions, Git and hardware
        metadata. Unavailable or non-serialisable fields are None. ``git_dirty``
        ignores untracked files. GPU names are an empty list when CUDA is absent.
        Python's version comes from the interpreter; distribution versions come
        from package metadata without importing those packages.
    """

    def git_output(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=Path(runner_path).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

    def gpu_names():
        if not torch_module.cuda.is_available():
            return []
        return [
            torch_module.cuda.get_device_name(index)
            for index in range(torch_module.cuda.device_count())
        ]

    versions = {"python": _capture(platform.python_version)}
    for package in (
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
    ):
        versions[package] = _capture(lambda: metadata.version(package))

    return {
        "config": _capture(lambda: config),
        "environment_variables": _capture(
            lambda: {"LEMAT_HULL_METHOD": os.environ["LEMAT_HULL_METHOD"]}
            if "LEMAT_HULL_METHOD" in os.environ
            else {}
        ),
        "versions": versions,
        "git_commit": _capture(lambda: git_output("rev-parse", "HEAD")),
        "git_dirty": _capture(
            lambda: bool(git_output("status", "--porcelain", "--untracked-files=no"))
        ),
        "hardware": {
            "gpu_names": _capture(gpu_names),
            "cpu_count": _capture(os.cpu_count),
        },
    }
