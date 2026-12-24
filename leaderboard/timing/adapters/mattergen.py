"""Adapter for MatterGen (microsoft/mattergen).

Config keys:
  - repo_dir: optional path to mattergen checkout
  - pretrained_name: HF pretrained name (default "mp_20_base")
  - model_path: optional local directory containing checkpoints/last.ckpt and config.yaml
  - sampling_config_name: str (default "default")
  - diffusion_guidance_factor: float (default 0.0)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class MatterGenAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.pretrained_name = self.config.get("pretrained_name", "mp_20_base")
        self.model_path = self.config.get("model_path")
        self.sampling_config_name = str(self.config.get("sampling_config_name", "default"))
        self.guidance = float(self.config.get("diffusion_guidance_factor", 0.0))
        self.checkpoint_info = None
        self._generator_cls = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def load(self) -> dict[str, Any]:
        import math

        import numpy as np

        if not hasattr(np, "math"):
            np.math = math  # type: ignore[attr-defined]

        if self.repo_dir:
            repo_str = str(Path(self.repo_dir).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
        from mattergen.generator import CrystalGenerator

        self._tmpdir = tempfile.TemporaryDirectory(prefix="mattergen_timing_")
        if self.model_path:
            self.checkpoint_info = MatterGenCheckpointInfo(
                model_path=Path(self.model_path),
                load_epoch="last",
            )
        else:
            self.checkpoint_info = MatterGenCheckpointInfo.from_hf_hub(self.pretrained_name)

        self._generator_cls = CrystalGenerator
        # Pre-instantiate once to verify checkpoint load on GPU (timed as load_seconds)
        self._gen = self._generator_cls(
            checkpoint_info=self.checkpoint_info,
            properties_to_condition_on={},
            batch_size=1,
            num_batches=1,
            sampling_config_name=self.sampling_config_name,
            record_trajectories=False,
            diffusion_guidance_factor=self.guidance,
        )
        # Touch cached diffusion module to ensure weights are loaded into VRAM during load()
        _ = self._gen.model
        return {
            "adapter": "mattergen",
            "pretrained_name": self.pretrained_name,
            "model_path": str(self.model_path) if self.model_path else None,
            "sampling_config_name": self.sampling_config_name,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch

        assert self._gen is not None and self._tmpdir is not None
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self._gen.batch_size = batch_size
        self._gen.num_batches = 1
        out_dir = Path(self._tmpdir.name) / f"bs{batch_size}_s{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            structures = self._gen.generate(output_dir=str(out_dir))
            produced = len(structures) if structures is not None else batch_size
            del structures
        return produced

    def cleanup(self) -> None:
        self._gen = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
