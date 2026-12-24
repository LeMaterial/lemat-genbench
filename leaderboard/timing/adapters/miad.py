"""Adapter for MiAD (andrey-okhotin/miad).

Config keys:
  - repo_dir: path to miad checkout
  - ckpt_path: path to miad_mp20_epoch8000.pt
  - config_path: optional YAML config (default <repo_dir>/saved_configs/generate_miad_mp20.yaml)
  - diffusion_steps: int (default 1000)
  - modifications: str (default "miad:add_mirage_atoms_upto25")
  - initial_slots: int (default 25)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class _NullLogger:
    def fprint(self, *args: Any, **kwargs: Any) -> None:
        pass

    def save(self) -> None:
        pass


class MiADAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.config_path = self.config.get("config_path")
        self.diffusion_steps = int(self.config.get("diffusion_steps", 1000))
        self.modifications = str(self.config.get("modifications", "miad:add_mirage_atoms_upto25"))
        self.initial_slots = int(self.config.get("initial_slots", 25))
        self.model = None
        self.diffusion = None

    def load(self) -> dict[str, Any]:
        import yaml

        if not self.repo_dir:
            raise ValueError("MiAD adapter requires 'repo_dir'.")
        repo_path = Path(self.repo_dir).resolve()
        lib_str = str(repo_path / "lib")
        for p in (lib_str, str(repo_path)):
            if p not in sys.path:
                sys.path.insert(0, p)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"MiAD checkpoint not found at {self.ckpt_path!r}.")

        os.environ["MODIFICATIONS_FIELD"] = self.modifications

        cfg_path = Path(self.config_path) if self.config_path else (repo_path / "saved_configs" / "generate_miad_mp20.yaml")
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)
        diff_cfg = dict(cfg["diffusion"])
        diff_cfg["num_steps"] = self.diffusion_steps

        from diffusion.init_diffusion import init_diffusion
        from ml_collections import ConfigDict
        from models.init_model import load_model_from_path

        self.diffusion = init_diffusion(ConfigDict(diff_cfg), _NullLogger())
        self.model = load_model_from_path(str(self.ckpt_path))
        self.model.eval()

        import torch

        if self.device.startswith("cuda") and torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            self.model = self.model.cuda(dev_idx)
            self.diffusion.cuda(dev_idx)
        else:
            self.model = self.model.to(self.device)
            if hasattr(self.diffusion, "to"):
                self.diffusion.to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "miad",
            "ckpt_path": str(self.ckpt_path),
            "diffusion_steps": self.diffusion_steps,
            "initial_slots": self.initial_slots,
            "modifications": self.modifications,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch
        from torch_geometric.data import Batch, Data

        assert self.model is not None and self.diffusion is not None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        n_slots = self.initial_slots
        crystal_batch = Batch.from_data_list(
            [Data(num_atoms=torch.LongTensor([n_slots]), num_nodes=n_slots) for _ in range(batch_size)]
        )
        dev = torch.cuda.current_device() if self.device.startswith("cuda") and torch.cuda.is_available() else self.device
        batch = {
            "x0": [None, None, None],
            "batch_size": batch_size,
            "num_atoms": crystal_batch.num_nodes,
            "device": dev,
            "batch": crystal_batch.to(dev),
        }

        with torch.no_grad():
            out = self.diffusion.sampling_procedure(
                model=self.model,
                batch=batch,
                progress_printer=lambda t: None,
            )
            del out, batch, crystal_batch
        return batch_size

    def cleanup(self) -> None:
        self.model = None
        self.diffusion = None
