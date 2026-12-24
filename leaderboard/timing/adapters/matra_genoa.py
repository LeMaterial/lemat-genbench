"""Adapter for Matra-Genoa (ppdebreuck/matra-genoa).

Config keys:
  - repo_dir: optional path to matra-genoa checkout (uses repo_dir/src on sys.path)
  - ckpt_path: path to matraMP.ckpt
  - model_name: model identifier (default "Matra-Genoa-MP")
  - forward: int (default 150)
  - temperature: float (default 0.75)
  - condition: str | None (default None -> model's "EHULL_DISC EH0")
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class MatraGenoaAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.model_name = str(self.config.get("model_name", "Matra-Genoa-MP"))
        self.forward = int(self.config.get("forward", 150))
        self.temperature = float(self.config.get("temperature", 0.75))
        self.condition = self.config.get("condition")
        self.model = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def load(self) -> dict[str, Any]:
        if self.repo_dir:
            src_dir = Path(self.repo_dir).resolve() / "src"
            add_path = str(src_dir if src_dir.is_dir() else Path(self.repo_dir).resolve())
            if add_path not in sys.path:
                sys.path.insert(0, add_path)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(
                f"Matra-Genoa checkpoint not found at {self.ckpt_path!r}. "
                "Set adapter_args.ckpt_path to matraMP.ckpt."
            )

        from matra_genoa import MatraGenoa

        self._tmpdir = tempfile.TemporaryDirectory(prefix="matra_genoa_")
        self.model = (
            MatraGenoa(
                model_name=self.model_name,
                checkpoint_path=str(self.ckpt_path),
                work_dir=self._tmpdir.name,
                verbose=False,
            )
            .to(self.device)
            .eval()
        )
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "matra_genoa",
            "model_name": self.model_name,
            "ckpt_path": str(self.ckpt_path),
            "device": str(self.model.device),
            "forward": self.forward,
            "temperature": self.temperature,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import random

        import numpy as np
        import torch

        assert self.model is not None
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            out = self.model.generate(
                n=batch_size,
                forward=self.forward,
                T=self.temperature,
                batch_size=batch_size,
                condition=self.condition,
                order=None,
                progress=False,
            )
            produced = len(out)
            del out
        return produced

    def cleanup(self) -> None:
        self.model = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
