"""Adapter for SGFM (omri1348/SGFM).

SGFM's released DNG `model.sample(batch, ...)` structurally operates on single-crystal
batches (`k = z[0, 3:9].unsqueeze(0)` in `src/sgfm/pl_modules/sgfm_model.py`).
Accordingly `batch_size > 1` is rejected so search/benchmark accurately reflects the
model's maximum supported batch size of 1.

Config keys:
  - repo_dir: path to SGFM checkout
  - ckpt_dir: directory containing model.ckpt and hparams.yaml
  - num_steps: int (default 500)
  - slope_k: float (default 3.0)
  - slope_x: float (default 5.0)
  - template_pool_size: int (default 128)
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class SGFMAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_dir = self.config.get("ckpt_dir")
        self.num_steps = int(self.config.get("num_steps", 500))
        self.slope_k = float(self.config.get("slope_k", 3.0))
        self.slope_x = float(self.config.get("slope_x", 5.0))
        self.template_pool_size = int(self.config.get("template_pool_size", 128))
        self.model = None
        self._templates: list[dict[str, Any]] = []
        self._k_mean = None
        self._k_std = None
        self._cf = None
        self._collate_fn = None
        self._sample_x0 = None
        self._logmap2 = None

    def _load_or_build_templates(self, repo_path: Path, ckpt_dir: Path) -> None:
        import pandas as pd
        import torch
        from sgfm.common.data_utils import preprocess

        cache_file = ckpt_dir / f"mp20_templates_{self.template_pool_size}.pt"
        if cache_file.is_file():
            payload = torch.load(str(cache_file), map_location="cpu", weights_only=False)
            self._templates = payload["cached_data"]
            self._k_mean = payload["mean"].float()
            self._k_std = payload["std"].float()
            return

        train_csv = repo_path / "data" / "mp_20" / "train.csv"
        if not train_csv.is_file():
            raise FileNotFoundError(f"SGFM MP-20 train.csv not found at {train_csv}")

        df = pd.read_csv(train_csv)
        sub_n = min(len(df), max(self.template_pool_size, 32))
        df_sub = df.sample(n=sub_n, random_state=42).reset_index(drop=True)
        with tempfile.TemporaryDirectory() as td:
            sub_csv = Path(td) / "train_sub.csv"
            df_sub.to_csv(sub_csv, index=False)
            cached = preprocess(
                str(sub_csv),
                num_workers=4,
                niggli=True,
                primitive=False,
                graph_method="crystalnn",
                symprec=0.1,
                angle_tolerance=5.0,
                use_space_group=True,
            )

        ks = torch.stack([torch.tensor(d["ks"], dtype=torch.float32) for d in cached], dim=0)
        mean = ks.mean(dim=0)
        std = ks.std(dim=0).clamp_min(1e-6)
        torch.save({"cached_data": cached, "mean": mean, "std": std}, str(cache_file))
        self._templates = cached
        self._k_mean = mean
        self._k_std = std

    def load(self) -> dict[str, Any]:
        if not self.repo_dir:
            raise ValueError("SGFM adapter requires 'repo_dir'.")
        repo_path = Path(self.repo_dir).resolve()
        for p in (str(repo_path / "src"), str(repo_path)):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ["PROJECT_ROOT"] = str(repo_path)

        if not self.ckpt_dir or not Path(self.ckpt_dir).exists():
            raise FileNotFoundError(f"SGFM ckpt_dir not found at {self.ckpt_dir!r}.")
        ckpt_dir = Path(self.ckpt_dir)
        model_ckpt = ckpt_dir / "model.ckpt"
        if not model_ckpt.is_file():
            raise FileNotFoundError(f"SGFM model.ckpt not found at {model_ckpt}.")

        from sgfm.common.data_utils import logmap2, sample_x0
        from sgfm.common.eval_utils import load_model
        from sgfm.pl_data.dataset import cryst_collate_fn
        from sgfm.pl_modules.lattice.crystal_family import CrystalFamily

        self.model = load_model(model_ckpt)
        self.model.to(self.device).eval()
        self._cf = CrystalFamily()
        self._collate_fn = cryst_collate_fn
        self._sample_x0 = sample_x0
        self._logmap2 = logmap2
        self._load_or_build_templates(repo_path, ckpt_dir)

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "sgfm",
            "ckpt_dir": str(ckpt_dir),
            "num_steps": self.num_steps,
            "slope_k": self.slope_k,
            "slope_x": self.slope_x,
            "template_pool_size": len(self._templates),
            "max_supported_batch_size": 1,
            "n_params": n_params,
        }

    def _build_item(self, data_dict: dict[str, Any]) -> Any:
        import torch
        from torch_geometric.data import Data

        frac_coords, atom_types, _, _, _, _, num_atoms = data_dict["graph_arrays"]
        frac_coords = torch.tensor(frac_coords, dtype=torch.float32)
        point_g = data_dict["Point_G"]
        g_inv_perm = data_dict["G_inv_permutation"]
        x0 = self._sample_x0(data_dict["wyckoff_ops"])
        u = -self._logmap2(frac_coords, x0, data_dict["wyckoff_ops"])
        tmp_x = self._sample_x0(data_dict["wyckoff_ops"])
        u_mask = -self._logmap2(tmp_x, x0, data_dict["wyckoff_ops"])
        k = torch.tensor(data_dict["ks"], dtype=torch.float32)
        mask, bias = self._cf.get_spacegroup_constraint(data_dict["spacegroup"])
        orbit_sizes = torch.LongTensor([w.shape[0] for w in data_dict["wyckoff_ops"]])
        num_orbits = torch.tensor([orbit_sizes.shape[0]]).long()
        return Data(
            frac_coords=frac_coords,
            atom_types=torch.LongTensor(atom_types),
            Point_G=point_g,
            num_nodes=num_atoms,
            num_atoms=num_atoms,
            x0=x0,
            u=u,
            u_mask=u_mask,
            k=k.unsqueeze(0),
            k_mask=mask.unsqueeze(0),
            k_bias=bias.unsqueeze(0),
            G_inv_permutation=g_inv_perm,
            group_sizes=torch.tensor([point_g.shape[0]]).long(),
            k_mean=self._k_mean.unsqueeze(0),
            k_std=self._k_std.unsqueeze(0),
            orbit_sizes=orbit_sizes,
            num_orbits=num_orbits,
        )

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch

        assert self.model is not None and self._templates
        if batch_size != 1:
            raise RuntimeError(
                f"SGFM DNG sample() only supports batch_size=1 (got {batch_size}); "
                "upstream sgfm_model.py hardcodes k = z[0, 3:9]."
            )

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        idx = int(seed) % len(self._templates)
        item = self._build_item(self._templates[idx])
        batch = self._collate_fn([item]).to(self.device)
        with torch.inference_mode():
            out = self.model.sample(
                batch,
                self.num_steps,
                slope_k=self.slope_k,
                slope_x=self.slope_x,
            )
            del out, batch, item
        return 1

    def cleanup(self) -> None:
        self.model = None
        self._templates = []
