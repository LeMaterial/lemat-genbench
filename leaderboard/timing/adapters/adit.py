"""Adapter for ADiT (facebookresearch/all-atom-diffusion-transformer).

Config keys:
  - repo_dir: path to all-atom-diffusion-transformer checkout
  - ldm_ckpt_path: path to ldm.ckpt
  - vae_ckpt_path: path to vae.ckpt
  - num_timesteps: int (default 500)
  - cfg_scale: float (default 2.0)
  - dataset_idx: int (default 0 for MP-20)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class ADiTAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ldm_ckpt_path = self.config.get("ldm_ckpt_path")
        self.vae_ckpt_path = self.config.get("vae_ckpt_path")
        self.num_timesteps = int(self.config.get("num_timesteps", 500))
        self.cfg_scale = float(self.config.get("cfg_scale", 2.0))
        self.dataset_idx = int(self.config.get("dataset_idx", 0))
        self.model = None
        self.num_nodes_bincount = None

    def load(self) -> dict[str, Any]:
        import torch

        if self.repo_dir:
            repo_path = Path(self.repo_dir).resolve()
            if str(repo_path) not in sys.path:
                sys.path.insert(0, str(repo_path))
            os.environ.setdefault("PROJECT_ROOT", str(repo_path))

        if not self.ldm_ckpt_path or not Path(self.ldm_ckpt_path).is_file():
            raise FileNotFoundError(f"ADiT ldm.ckpt not found at {self.ldm_ckpt_path!r}.")
        if not self.vae_ckpt_path or not Path(self.vae_ckpt_path).is_file():
            raise FileNotFoundError(f"ADiT vae.ckpt not found at {self.vae_ckpt_path!r}.")

        # ADiT's ldm_module imports visualization/molecule evaluators (tkinter, openbabel, posebusters)
        # that are unused during crystal sample_and_decode; stub them when absent.
        import types

        if "src.tools.ase_notebook" not in sys.modules:
            try:
                import tkinter  # noqa: F401
            except ImportError:
                ase_nb = types.ModuleType("src.tools.ase_notebook")
                ase_nb.AseView = lambda *a, **kw: None
                sys.modules["src.tools.ase_notebook"] = ase_nb

        if "src.eval.molecule_generation" not in sys.modules:
            try:
                import openbabel  # noqa: F401
            except ImportError:
                mol_eval = types.ModuleType("src.eval.molecule_generation")
                mol_eval.MoleculeGenerationEvaluator = lambda *a, **kw: None
                sys.modules["src.eval.molecule_generation"] = mol_eval
                mol_rec = types.ModuleType("src.eval.molecule_reconstruction")
                mol_rec.MoleculeReconstructionEvaluator = lambda *a, **kw: None
                sys.modules["src.eval.molecule_reconstruction"] = mol_rec

        # Stub crystal/MOF evaluators so checkpoint loading does not try to open the
        # training author's hardcoded MP-20 CSV path (/home/ckj24/.../all.csv).
        for mod_name, cls_name in (
            ("src.eval.crystal_generation", "CrystalGenerationEvaluator"),
            ("src.eval.mof_generation", "MOFGenerationEvaluator"),
        ):
            if mod_name not in sys.modules:
                stub = types.ModuleType(mod_name)
                setattr(stub, cls_name, lambda *a, **kw: None)
                sys.modules[mod_name] = stub

        import pandas as pd

        from src.models.ldm_module import LatentDiffusionLitModule

        _orig_read_csv = pd.read_csv
        _orig_torch_load = torch.load

        def _safe_read_csv(path: Any, *a: Any, **kw: Any) -> Any:
            if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
                return pd.DataFrame({"cif": [], "smiles": []})
            return _orig_read_csv(path, *a, **kw)

        _mp20_bincount = torch.tensor(
            [
                0.0, 0.002174, 0.021080, 0.019827, 0.152908, 0.047133,
                0.084610, 0.021080, 0.078088, 0.034382, 0.097287,
                0.013347, 0.096624, 0.021190, 0.065411, 0.017504,
                0.066369, 0.013899, 0.061357, 0.014746, 0.070984,
            ],
            dtype=torch.float32,
        )

        def _safe_torch_load(path: Any, *a: Any, **kw: Any) -> Any:
            if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
                sp = str(path)
                if sp.endswith("smiles.pt"):
                    return []
                if "num_nodes_bincount" in sp:
                    return _mp20_bincount.clone()
                if sp.endswith(".pt"):
                    return torch.ones(231, dtype=torch.float32)
            return _orig_torch_load(path, *a, **kw)

        pd.read_csv = _safe_read_csv  # type: ignore[assignment]
        torch.load = _safe_torch_load  # type: ignore[assignment]
        try:
            self.model = LatentDiffusionLitModule.load_from_checkpoint(
                str(self.ldm_ckpt_path),
                autoencoder_ckpt=str(self.vae_ckpt_path),
                map_location=self.device,
            )
        finally:
            pd.read_csv = _orig_read_csv  # type: ignore[assignment]
            torch.load = _orig_torch_load  # type: ignore[assignment]

        self.model.to(self.device)
        self.model.eval()
        if hasattr(self.model, "setup"):
            try:
                self.model.setup("predict")
            except Exception:
                pass
        self.model.interpolant.num_timesteps = self.num_timesteps

        if hasattr(self.model, "num_nodes_bincount") and isinstance(self.model.num_nodes_bincount, dict) and "mp20" in self.model.num_nodes_bincount:
            self.num_nodes_bincount = self.model.num_nodes_bincount["mp20"]
        elif self.repo_dir and (Path(self.repo_dir) / "data" / "mp_20" / "num_nodes_bincount.pt").is_file():
            bc_path = Path(self.repo_dir) / "data" / "mp_20" / "num_nodes_bincount.pt"
            self.num_nodes_bincount = torch.load(bc_path, map_location="cpu", weights_only=False)
        else:
            # Empirical MP-20 atom-count probabilities for N=0..20
            self.num_nodes_bincount = torch.tensor(
                [
                    0.0, 0.002174, 0.021080, 0.019827, 0.152908, 0.047133,
                    0.084610, 0.021080, 0.078088, 0.034382, 0.097287,
                    0.013347, 0.096624, 0.021190, 0.065411, 0.017504,
                    0.066369, 0.013899, 0.061357, 0.014746, 0.070984,
                ],
                dtype=torch.float32,
            )

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "adit",
            "ldm_ckpt_path": str(self.ldm_ckpt_path),
            "vae_ckpt_path": str(self.vae_ckpt_path),
            "num_timesteps": self.num_timesteps,
            "cfg_scale": self.cfg_scale,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch

        assert self.model is not None and self.num_nodes_bincount is not None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            out = self.model.sample_and_decode(
                num_nodes_bincount=self.num_nodes_bincount,
                spacegroups_bincount=None,
                batch_size=batch_size,
                cfg_scale=self.cfg_scale,
                dataset_idx=self.dataset_idx,
            )
            del out
        return batch_size

    def cleanup(self) -> None:
        self.model = None
