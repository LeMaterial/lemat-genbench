"""Adapter for Zatom-1-WD (Zatom-AI/zatom).

Config keys:
  - repo_dir: path to Zatom-AI/zatom checkout
  - ckpt_path: path to zatom_1_wd_joint_pretraining_paper_weights.ckpt
  - steps: int (default 100)
  - cfg_scale: float (default 0.0)
  - dataset_index: int (default 0 for MP-20)
  - dataset_idx: int (default 0 for Periodic)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter

# MP-20 empirical atom-count weights for N=0..20 (index 0 has weight 0).
MP20_NODE_BINCOUNT = [
    0.0,
    0.002174, 0.021080, 0.019827, 0.152908, 0.047133,
    0.084610, 0.021080, 0.078088, 0.034382, 0.097287,
    0.013347, 0.096624, 0.021190, 0.065411, 0.017504,
    0.066369, 0.013899, 0.061357, 0.014746, 0.070984,
]


class ZatomAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.steps = int(self.config.get("steps", 100))
        self.cfg_scale = float(self.config.get("cfg_scale", 0.0))
        self.dataset_index = int(self.config.get("dataset_index", 0))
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

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"Zatom checkpoint not found at {self.ckpt_path!r}.")

        # Zatom imports mofchecker (QMOF150) and ADiT-derived visualization/molecule evaluators
        # (tkinter, openbabel) that are unused for MP-20 crystal sampling; stub them when absent.
        import types

        if "mofchecker" not in sys.modules:
            try:
                import mofchecker  # noqa: F401
            except ImportError:
                mc = types.ModuleType("mofchecker")
                mc.MOFChecker = object
                sys.modules["mofchecker"] = mc

        if "zatom.tools.ase_notebook" not in sys.modules:
            try:
                import tkinter  # noqa: F401
            except ImportError:
                ase_nb = types.ModuleType("zatom.tools.ase_notebook")
                ase_nb.AseView = lambda *a, **kw: None
                sys.modules["zatom.tools.ase_notebook"] = ase_nb

        if "zatom.eval.molecule_generation" not in sys.modules:
            try:
                import openbabel  # noqa: F401
            except ImportError:
                mol_eval = types.ModuleType("zatom.eval.molecule_generation")
                mol_eval.MoleculeGenerationEvaluator = lambda *a, **kw: None
                sys.modules["zatom.eval.molecule_generation"] = mol_eval

        if "jvp_flash_attention" not in sys.modules:
            try:
                import jvp_flash_attention  # noqa: F401
            except ImportError:
                jvp_pkg = types.ModuleType("jvp_flash_attention")
                jvp_sub = types.ModuleType("jvp_flash_attention.jvp_attention")
                jvp_sub.JVPAttn = object
                sys.modules["jvp_flash_attention"] = jvp_pkg
                sys.modules["jvp_flash_attention.jvp_attention"] = jvp_sub

        import pandas as pd
        from zatom.models.zatom import Zatom

        _orig_read_csv = pd.read_csv
        _orig_torch_load = torch.load
        _orig_on_load_ckpt = Zatom.on_load_checkpoint
        _orig_configure_model = Zatom.configure_model
        _mp20_bincount = torch.tensor(MP20_NODE_BINCOUNT, dtype=torch.float32)

        def _safe_read_csv(path: Any, *a: Any, **kw: Any) -> Any:
            if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
                return pd.DataFrame({"cif": [], "smiles": []})
            return _orig_read_csv(path, *a, **kw)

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
        # Zatom.on_load_checkpoint and configure_model access self.trainer (only valid during fit).
        Zatom.on_load_checkpoint = lambda self, checkpoint: None  # type: ignore[method-assign]
        Zatom.configure_model = lambda self: None  # type: ignore[method-assign]
        try:
            self.model = Zatom.load_from_checkpoint(str(self.ckpt_path), map_location=self.device)
        finally:
            pd.read_csv = _orig_read_csv  # type: ignore[assignment]
            torch.load = _orig_torch_load  # type: ignore[assignment]
            Zatom.on_load_checkpoint = _orig_on_load_ckpt  # type: ignore[method-assign]
            Zatom.configure_model = _orig_configure_model  # type: ignore[method-assign]
        self.model.to(self.device).eval()

        if (
            hasattr(self.model, "num_nodes_bincount")
            and isinstance(self.model.num_nodes_bincount, dict)
            and self.model.num_nodes_bincount.get("mp20") is not None
        ):
            self.num_nodes_bincount = self.model.num_nodes_bincount["mp20"]
        else:
            self.num_nodes_bincount = torch.tensor(MP20_NODE_BINCOUNT, dtype=torch.float32)

        if not hasattr(self.model, "max_num_nodes"):
            max_n = int(len(self.num_nodes_bincount) - 1)
            if hasattr(self.model, "model") and getattr(self.model.model, "jvp_attn", False):
                min_n = max(max_n, 32)
                max_n = 1 << (min_n - 1).bit_length()
            self.model.max_num_nodes = max_n

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "zatom",
            "ckpt_path": str(self.ckpt_path),
            "steps": self.steps,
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
                dataset_index=self.dataset_index,
                dataset_idx=self.dataset_idx,
                steps=self.steps,
            )
            del out
        return batch_size

    def cleanup(self) -> None:
        self.model = None
