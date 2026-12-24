"""Adapter for Chemeleon2 (hspark1212/chemeleon2).

Config keys:
  - repo_dir: path to chemeleon2 checkout
  - ldm_ckpt_path: path to ldm_rl_dng_*.ckpt
  - vae_ckpt_path: path to dng_*_v*.ckpt
  - num_atom_distribution: key in NUM_ATOM_DISTRIBUTIONS (default "mp-20")
  - sampler: "ddim" (default) or "ddpm"
  - sampling_steps: int (default 50)
  - cfg_scale: float (default 2.0)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class Chemeleon2Adapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ldm_ckpt_path = self.config.get("ldm_ckpt_path")
        self.vae_ckpt_path = self.config.get("vae_ckpt_path")
        self.num_atom_distribution = str(self.config.get("num_atom_distribution", "mp-20"))
        self.sampler = str(self.config.get("sampler", "ddim"))
        self.sampling_steps = int(self.config.get("sampling_steps", 50))
        self.cfg_scale = float(self.config.get("cfg_scale", 2.0))
        self.model = None
        self._create_empty_batch = None
        self.atom_keys: list[int] | None = None
        self.atom_probs: list[float] | None = None

    def load(self) -> dict[str, Any]:
        if self.repo_dir:
            repo_str = str(Path(self.repo_dir).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        if not self.ldm_ckpt_path or not Path(self.ldm_ckpt_path).is_file():
            raise FileNotFoundError(f"Chemeleon2 LDM checkpoint not found at {self.ldm_ckpt_path!r}.")
        if not self.vae_ckpt_path or not Path(self.vae_ckpt_path).is_file():
            raise FileNotFoundError(f"Chemeleon2 VAE checkpoint not found at {self.vae_ckpt_path!r}.")

        from src.data.num_atom_distributions import NUM_ATOM_DISTRIBUTIONS
        from src.data.schema import create_empty_batch
        from src.ldm_module.ldm_module import LDMModule

        dist = NUM_ATOM_DISTRIBUTIONS[self.num_atom_distribution]
        self.atom_keys = list(dist.keys())
        self.atom_probs = list(dist.values())
        self._create_empty_batch = create_empty_batch

        self.model = LDMModule.load_from_checkpoint(
            str(self.ldm_ckpt_path),
            vae_ckpt_path=str(self.vae_ckpt_path),
            map_location=self.device,
            weights_only=False,
        )
        self.model.to(self.device)
        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "chemeleon2",
            "ldm_ckpt_path": str(self.ldm_ckpt_path),
            "vae_ckpt_path": str(self.vae_ckpt_path),
            "sampler": self.sampler,
            "sampling_steps": self.sampling_steps,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch

        assert self.model is not None and self._create_empty_batch is not None
        assert self.atom_keys is not None and self.atom_probs is not None
        rng = np.random.default_rng(seed)
        num_atoms = rng.choice(self.atom_keys, p=self.atom_probs, size=batch_size).tolist()

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        batch = self._create_empty_batch(num_atoms, device=self.device)
        batch.y = None
        with torch.inference_mode():
            out = self.model.sample(
                batch,
                sampler=self.sampler,
                sampling_steps=self.sampling_steps,
                cfg_scale=self.cfg_scale,
                return_structure=False,
            )
            del out, batch
        return batch_size

    def cleanup(self) -> None:
        self.model = None
