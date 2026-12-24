"""Adapter for Crystalite (joshrosie/crystalite).

Config keys:
  - repo_dir: path to crystalite checkout
  - ckpt_path: path to best.pt
  - data_root: optional path to mp20 data directory (default <repo_dir>/data/mp20)
  - dataset_name: str (default "mp20")
  - nmax: int (default 20)
  - sample_num_steps: int (default 150)
  - sample_mode: "ema" (default) or "regular"
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter

# MP-20 training-set empirical atom count distribution for N=1..20 (from DiffCSP/Chemeleon).
MP20_ATOM_PROBS_1_TO_20 = [
    0.002174, 0.021080, 0.019827, 0.152908, 0.047133,
    0.084610, 0.021080, 0.078088, 0.034382, 0.097287,
    0.013347, 0.096624, 0.021190, 0.065411, 0.017504,
    0.066369, 0.013899, 0.061357, 0.014746, 0.070984,
]


class CrystaliteAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "mixed") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.data_root = self.config.get("data_root")
        self.dataset_name = str(self.config.get("dataset_name", "mp20"))
        self.nmax = int(self.config.get("nmax", 20))
        self.sample_num_steps = int(self.config.get("sample_num_steps", 150))
        self.sample_mode = str(self.config.get("sample_mode", "ema"))
        self.model = None
        self.count_probs = None
        self.type_encoding = None
        self.sampler_kwargs: dict[str, Any] = {}
        self._edm_sampler = None
        self._sample_num_atoms = None
        self.autocast_dtype = None

    def load(self) -> dict[str, Any]:
        import torch

        if self.repo_dir:
            repo_path = Path(self.repo_dir).resolve()
            if str(repo_path) not in sys.path:
                sys.path.insert(0, str(repo_path))
            if not self.data_root:
                self.data_root = str(repo_path / "data" / self.dataset_name)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"Crystalite checkpoint not found at {self.ckpt_path!r}.")

        from src.crystalite.sampler import edm_sampler
        from src.sample_crystalite_ckpt import (
            VZ,
            _apply_ema_state_dict,
            _build_model_from_ckpt,
            _cfg_value,
            _load_checkpoint,
            _prepare_dataset_context,
            _sample_num_atoms,
            resolve_type_encoding,
        )

        device = torch.device(self.device)
        ckpt = _load_checkpoint(Path(self.ckpt_path))
        self.type_encoding = resolve_type_encoding(ckpt, vz=VZ)
        self.model, model_args = _build_model_from_ckpt(ckpt=ckpt, device=device)

        if self.sample_mode == "ema" and ckpt.get("ema_state_dict") is not None:
            _apply_ema_state_dict(self.model, ckpt["ema_state_dict"])
        self.model.to(device).eval()

        # Load empirical atom counts from data_root if present, else fallback to standard MP-20 distribution.
        count_probs = None
        if self.data_root and Path(self.data_root).exists():
            try:
                count_probs, _ = _prepare_dataset_context(
                    data_root=self.data_root,
                    dataset_name=self.dataset_name,
                    nmax=self.nmax,
                    want_empirical_counts=True,
                    want_allowed_mask=False,
                )
            except Exception:
                count_probs = None
        if count_probs is None:
            probs = torch.tensor(MP20_ATOM_PROBS_1_TO_20[: self.nmax], dtype=torch.float32)
            probs = probs / probs.sum()
            count_probs = probs
        self.count_probs = count_probs.to(device)

        self.sampler_kwargs = {
            "sigma_min": float(_cfg_value(None, model_args, "sigma_min", 0.002)),
            "sigma_max": float(_cfg_value(None, model_args, "sigma_max", 80.0)),
            "rho": float(_cfg_value(None, model_args, "rho", 7.0)),
            "S_churn": float(_cfg_value(None, model_args, "S_churn", 20.0)),
            "S_min": float(_cfg_value(None, model_args, "S_min", 0.0)),
            "S_max": float(_cfg_value(None, model_args, "S_max", 999.0)),
            "S_noise": float(_cfg_value(None, model_args, "S_noise", 1.0)),
            "sigma_data_type": float(_cfg_value(None, model_args, "sigma_data_type", 1.0)),
            "sigma_data_coord": float(_cfg_value(None, model_args, "sigma_data_coord", 0.25)),
            "sigma_data_lat": float(_cfg_value(None, model_args, "sigma_data_lattice", 1.0)),
            "aa_frac_max_scale": float(_cfg_value(None, model_args, "aa_frac_max_scale", 0.0)),
            "aa_rho_types": float(_cfg_value(None, model_args, "aa_rho_types", 0.0)),
            "aa_rho_coords": float(_cfg_value(None, model_args, "aa_rho_coords", 0.0)),
            "aa_rho_lattice": float(_cfg_value(None, model_args, "aa_rho_lattice", 0.0)),
            "lattice_repr": str(_cfg_value(None, model_args, "lattice_repr", "y1")),
        }

        if self.precision == "mixed":
            self.autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.autocast_dtype = None

        self._edm_sampler = edm_sampler
        self._sample_num_atoms = _sample_num_atoms

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "crystalite",
            "ckpt_path": str(self.ckpt_path),
            "sample_num_steps": self.sample_num_steps,
            "sample_mode": self.sample_mode,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch

        assert self.model is not None and self._edm_sampler is not None and self.count_probs is not None
        device = torch.device(self.device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        num_atoms = self._sample_num_atoms(
            bsz=batch_size,
            nmax=self.nmax,
            strategy="empirical",
            fixed_num_atoms=None,
            count_probs=self.count_probs,
            device=device,
            generator=gen,
        )
        arange = torch.arange(self.nmax, device=device)[None, :]
        pad_mask = arange >= num_atoms[:, None]

        with torch.inference_mode():
            out = self._edm_sampler(
                model=self.model,
                pad_mask=pad_mask,
                type_dim=self.type_encoding.type_dim,
                num_steps=self.sample_num_steps,
                generator=gen,
                autocast_dtype=self.autocast_dtype,
                fixed_atom_types=None,
                skip_type_scaling=False,
                **self.sampler_kwargs,
            )
            del out, pad_mask, num_atoms
        return batch_size

    def cleanup(self) -> None:
        self.model = None
