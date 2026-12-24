"""Adapter for Chemeleon1 / Chemeleon-DNG (hspark1212/chemeleon-dng).

Config keys:
  - repo_dir: optional path to chemeleon-dng checkout (if not installed in env)
  - ckpt_path: path to chemeleon_dng_{mp_20,alex_mp_20}_v0.0.2.ckpt
  - task: "dng" (default)
  - num_atom_distribution: key in NUM_ATOM_DISTRIBUTIONS (default "mp-20")
  - step_lr: float (default 1e-5)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class Chemeleon1Adapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.task = str(self.config.get("task", "dng"))
        self.num_atom_distribution = str(self.config.get("num_atom_distribution", "mp-20"))
        self.step_lr = float(self.config.get("step_lr", 1e-5))
        self.model = None
        self.atom_keys: list[int] | None = None
        self.atom_probs: list[float] | None = None

    def load(self) -> dict[str, Any]:
        if self.repo_dir:
            repo_str = str(Path(self.repo_dir).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(
                f"Chemeleon1 checkpoint not found at {self.ckpt_path!r}. "
                "Set adapter_args.ckpt_path to the .ckpt file."
            )

        from chemeleon_dng.dataset.num_atom_distributions import NUM_ATOM_DISTRIBUTIONS
        from chemeleon_dng.diffusion.diffusion_module import DiffusionModule

        dist = NUM_ATOM_DISTRIBUTIONS[self.num_atom_distribution]
        self.atom_keys = list(dist.keys())
        self.atom_probs = list(dist.values())

        self.model = DiffusionModule.load_from_checkpoint(self.ckpt_path, map_location=self.device)
        self.model.to(self.device)
        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "chemeleon1",
            "ckpt_path": str(self.ckpt_path),
            "task": self.task,
            "num_atom_distribution": self.num_atom_distribution,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch

        assert self.model is not None and self.atom_keys is not None and self.atom_probs is not None
        rng = np.random.default_rng(seed)
        batch_num_atoms = rng.choice(self.atom_keys, p=self.atom_probs, size=batch_size).tolist()

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            out = self.model.sample(
                task=self.task,
                num_atoms=batch_num_atoms,
                step_lr=self.step_lr,
                verbose=False,
            )
            produced = len(out)
            del out
        return produced

    def cleanup(self) -> None:
        self.model = None
