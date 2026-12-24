"""Adapter for SGEquiDiff (rees-c/sgequidiff).

Config keys:
  - repo_dir: path to sgequidiff checkout
  - ckpt_dir: directory containing best_*_snapshot.pt and config.yaml
  - load_best_submodules: bool (default True)
  - temperature: float (default 1.0)
  - diffusion_snr: float (default 0.4)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


def _load_sgequidiff_weights(model, ckpt_dir: str, device, load_best_submodules: bool) -> None:
    """Load SGEquiDiff submodule or full checkpoints without importing generate_crystals.py (which parses argv)."""
    import torch

    ckpt_path = Path(ckpt_dir)
    if load_best_submodules:
        mapping = {
            "best_space_group_snapshot.pt": "space_group_sampler",
            "best_lattice_snapshot.pt": "lattice_sampler",
            "best_wyckoff-transformer_snapshot.pt": "wyckoff_and_element_sampler",
            "best_diffusion_snapshot.pt": "atom_coord_diffusion_model",
        }
        for fname, attr in mapping.items():
            p = ckpt_path / fname
            if not p.is_file():
                raise FileNotFoundError(f"SGEquiDiff submodule checkpoint missing: {p}")
            sd = torch.load(str(p), map_location=device, weights_only=False)
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            getattr(model, attr).load_state_dict(sd)
    else:
        cand = next(ckpt_path.glob("*snapshot*.pt"), None)
        if cand is None:
            raise FileNotFoundError(f"No snapshot .pt found in {ckpt_path}")
        checkpoint = torch.load(str(cand), map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)


class SGEquiDiffAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_dir = self.config.get("ckpt_dir")
        self.load_best_submodules = bool(self.config.get("load_best_submodules", True))
        self.temperature = float(self.config.get("temperature", 1.0))
        self.diffusion_snr = float(self.config.get("diffusion_snr", 0.4))
        self.model = None

    def load(self) -> dict[str, Any]:
        import torch

        if self.repo_dir:
            repo_path = Path(self.repo_dir).resolve()
            for p in (str(repo_path / "src"), str(repo_path)):
                if p not in sys.path:
                    sys.path.insert(0, p)
            os.chdir(str(repo_path))

        if not self.ckpt_dir or not Path(self.ckpt_dir).exists():
            raise FileNotFoundError(f"SGEquiDiff ckpt_dir not found at {self.ckpt_dir!r}.")

        from utils.io_utils import convert_wandb_config_to_hydra_config
        from utils.train_utils import dispatch_model, experiment_setup

        device = torch.device(self.device)
        config_path = str(Path(self.ckpt_dir) / "config.yaml")
        cfg = convert_wandb_config_to_hydra_config(config_path)
        experiment_setup(cfg)

        self.model = dispatch_model(cfg, device)
        _load_sgequidiff_weights(self.model, str(self.ckpt_dir), device, self.load_best_submodules)
        self.model.to(device).eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "sgequidiff",
            "ckpt_dir": str(self.ckpt_dir),
            "temperature": self.temperature,
            "diffusion_snr": self.diffusion_snr,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch

        assert self.model is not None
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            samples = self.model.sample_crystal(
                batch_size,
                diffusion_snr=self.diffusion_snr,
                temperature=self.temperature,
                space_group_numbers=None,
                lattice_parameters=None,
            )
            produced = len(samples)
            del samples
        return produced

    def cleanup(self) -> None:
        self.model = None
