"""Generic subprocess adapter for wrapping any external crystal generator CLI.

Config keys:
  - command: str or list[str] template supporting {batch_size}, {seed}, {precision}, {out_dir}
  - cwd: optional working directory
  - env: optional dict[str, str] of extra environment variables
  - timeout_s: optional per-batch timeout (default 1800)

If the wrapped command prints a line starting with `TIMING_JSON:` containing a JSON object
with `sampling_seconds` (and optionally `n_samples`), that inner measurement is returned.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class GenericCommandAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.command = self.config.get("command")
        if not self.command:
            raise ValueError("generic_command adapter requires 'command' in adapter_args")
        self.cwd = self.config.get("cwd")
        self.extra_env = dict(self.config.get("env") or {})
        self.timeout_s = int(self.config.get("timeout_s", 1800))
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.last_inner_timing: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="mat_timing_cmd_")
        return {
            "adapter": "generic_command",
            "command": self.command,
            "cwd": self.cwd,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import os

        assert self._tmpdir is not None
        out_dir = Path(self._tmpdir.name) / f"bs{batch_size}_s{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fmt = {
            "batch_size": batch_size,
            "seed": seed,
            "precision": self.precision,
            "out_dir": str(out_dir),
        }
        if isinstance(self.command, str):
            cmd = shlex.split(self.command.format(**fmt))
        else:
            cmd = [str(part).format(**fmt) for part in self.command]

        env = os.environ.copy()
        env.update(self.extra_env)
        proc = subprocess.run(
            cmd,
            cwd=self.cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command exited with rc={proc.returncode}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
            )

        self.last_inner_timing = None
        for line in proc.stdout.splitlines():
            if line.startswith("TIMING_JSON:"):
                try:
                    self.last_inner_timing = json.loads(line[len("TIMING_JSON:") :].strip())
                except json.JSONDecodeError:
                    pass
        if self.last_inner_timing and "n_samples" in self.last_inner_timing:
            return int(self.last_inner_timing["n_samples"])
        return batch_size

    def cleanup(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
