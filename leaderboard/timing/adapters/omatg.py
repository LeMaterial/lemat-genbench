"""Adapter for OMatG (FERMat-ML/OMatG).

Config keys:
  - repo_dir: optional path to OMatG checkout
  - ckpt_path: path to EncDec-ODE-Gamma/checkpoint.ckpt
  - config_path: path to EncDec-ODE-Gamma/train.yaml
  - integration_time_steps: int (default 840)
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter

# MP-20 empirical atom count probabilities (N = 1..20)
MP20_ATOM_KEYS = list(range(1, 21))
MP20_ATOM_PROBS = [
    0.002174, 0.021080, 0.019827, 0.152908, 0.047133,
    0.084610, 0.021080, 0.078088, 0.034382, 0.097287,
    0.013347, 0.096624, 0.021190, 0.065411, 0.017504,
    0.066369, 0.013899, 0.061357, 0.014746, 0.070984,
]


def _import_symbol(dotted: str) -> Any:
    mod_name, attr = dotted.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def _instantiate_jsonargparse(obj: Any) -> Any:
    """Recursively instantiate LightningCLI/jsonargparse `class_path` + `init_args` specs."""
    if isinstance(obj, list):
        return [_instantiate_jsonargparse(x) for x in obj]
    if isinstance(obj, dict):
        if "class_path" in obj:
            cls = _import_symbol(obj["class_path"])
            raw_args = obj.get("init_args") or {}
            kwargs = {k: _instantiate_jsonargparse(v) for k, v in raw_args.items()}
            return cls(**kwargs)
        return {k: _instantiate_jsonargparse(v) for k, v in obj.items()}
    if isinstance(obj, str) and obj.startswith("omg.") and "." in obj:
        try:
            sym = _import_symbol(obj)
            if isinstance(sym, type):
                return sym()
            return sym
        except Exception:
            return obj
    return obj


class OMatGAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "mixed") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.config_path = self.config.get("config_path")
        self.steps = int(self.config.get("integration_time_steps", 840))
        self.model = None
        self._omg_data_cls = None

    def load(self) -> dict[str, Any]:
        import torch
        import yaml

        if self.repo_dir:
            repo_str = str(Path(self.repo_dir).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"OMatG checkpoint not found at {self.ckpt_path!r}.")
        if not self.config_path or not Path(self.config_path).is_file():
            raise FileNotFoundError(f"OMatG config train.yaml not found at {self.config_path!r}.")

        from omg.datamodule.omg_data import OMGData
        from omg.omg_lightning import OMGLightning

        self._omg_data_cls = OMGData
        with open(self.config_path, "r") as f:
            cfg = yaml.safe_load(f)
        model_cfg = _instantiate_jsonargparse(cfg["model"])
        self.model = OMGLightning(**model_cfg)
        ckpt = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device).eval()

        if hasattr(self.model, "si") and hasattr(self.model.si, "integration_time_steps"):
            self.model.si.integration_time_steps = self.steps
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "omatg",
            "ckpt_path": str(self.ckpt_path),
            "integration_time_steps": self.steps,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch
        from torch_geometric.data import Batch

        assert self.model is not None and self._omg_data_cls is not None
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        n_atoms_list = rng.choice(MP20_ATOM_KEYS, p=MP20_ATOM_PROBS, size=batch_size).tolist()
        items = []
        for n in n_atoms_list:
            item = self._omg_data_cls()
            item.species = torch.ones(n, dtype=torch.long)
            item.pos = torch.zeros((n, 3), dtype=torch.float32)
            item.cell = torch.eye(3, dtype=torch.float32).unsqueeze(0)
            item.n_atoms = torch.tensor([n], dtype=torch.long)
            item.pos_is_fractional = torch.tensor([True], dtype=torch.bool)
            items.append(item)
        x_1 = Batch.from_data_list(items)

        with torch.inference_mode():
            x_0 = self.model.sampler.sample_p_0(x_1).to(self.device)
            gen = self.model.si.integrate(x_0, self.model.model, save_intermediate=False)
            del gen, x_0, x_1
        return batch_size

    def cleanup(self) -> None:
        self.model = None
