"""Adapter for Orbitol (stases/orbitol, Wyckoff-orbit EDM crystal generator).

Config keys:
  - repo_dir: path to stases/orbitol checkout
  - core_root: path to pinned Crystalite core checkout (commit 03603fe)
  - data_home: path to ORBITOL_DATA_HOME containing tables/v1 and mp20/orbit_cache
  - ckpt_path: path to step_1500000.pt snapshot
  - sample_num_steps: int (default 25)
  - S_churn: float (default 10.0)
  - sigma_min: float (default 0.01)
  - sigma_max: float (default 3.0)
  - use_packed: bool (default True — uses Orbitol's compiled PackedDenoiser)
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class OrbitolAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "mixed") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.core_root = self.config.get("core_root")
        self.data_home = self.config.get("data_home")
        self.ckpt_path = self.config.get("ckpt_path")
        self.sample_num_steps = int(self.config.get("sample_num_steps", 25))
        self.s_churn = float(self.config.get("S_churn", 10.0))
        self.sigma_min = float(self.config.get("sigma_min", 0.01))
        self.sigma_max = float(self.config.get("sigma_max", 3.0))
        self.use_packed = bool(self.config.get("use_packed", True))
        self.model = None
        self._ema = None
        self._ema_backup = None
        self._cfg = None
        self._tb = None
        self._bank = None
        self._settings = None
        self._skeleton_batch = None
        self._orbit_edm_sampler = None
        self._packed_denoiser_cls = None
        self._token_chunks = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def load(self) -> dict[str, Any]:
        if not self.repo_dir:
            raise ValueError("Orbitol adapter requires 'repo_dir'.")
        if not self.core_root:
            raise ValueError("Orbitol adapter requires 'core_root' (Crystalite commit 03603fe).")
        if not self.data_home:
            raise ValueError("Orbitol adapter requires 'data_home'.")
        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"Orbitol snapshot not found at {self.ckpt_path!r}.")

        self._tmpdir = tempfile.TemporaryDirectory(prefix="orbitol_runs_")
        os.environ["ORBITOL_CORE_ROOT"] = str(Path(self.core_root).resolve())
        os.environ["ORBITOL_DATA_HOME"] = str(Path(self.data_home).resolve())
        os.environ["ORBITOL_RUNS_ROOT"] = self._tmpdir.name

        repo_str = str(Path(self.repo_dir).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from orbitol.packed import PackedDenoiser, token_chunks
        from orbitol.sample import autocast_dtype, load_snapshot, skeleton_batch
        from orbitol.sampler import orbit_edm_sampler

        overrides: dict[str, Any] = {
            "sample_num_steps": self.sample_num_steps,
            "S_churn": self.s_churn,
            "sigma_min": self.sigma_min,
            "sigma_max": self.sigma_max,
            "decode_impl": "reference",
        }
        if self.precision == "fp32":
            overrides["precision"] = "fp32"

        inputs, meta = load_snapshot(str(self.ckpt_path), device=self.device, overrides=overrides)
        self.model = inputs["model"]
        self._ema = inputs["ema"]
        self._cfg = inputs["cfg"]
        self._tb = inputs["tb"]
        self._bank = inputs["bank"]
        self._ema_backup = self._ema.apply(self.model)
        self.model.eval()

        self._settings = {
            **asdict(self._cfg),
            "num_steps": self._cfg.sample_num_steps,
            "aa_rho_types": 0.0,
            "autocast_dtype": autocast_dtype(self._cfg, self.device),
        }
        self._skeleton_batch = skeleton_batch
        self._orbit_edm_sampler = orbit_edm_sampler
        self._packed_denoiser_cls = PackedDenoiser
        self._token_chunks = token_chunks

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "orbitol",
            "ckpt_path": str(self.ckpt_path),
            "step": meta.get("step"),
            "sample_num_steps": self.sample_num_steps,
            "token_budget": self._cfg.sample_token_budget,
            "compile_trunk": self._cfg.compile_trunk,
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch

        assert (
            self.model is not None
            and self._cfg is not None
            and self._tb is not None
            and self._bank is not None
            and self._settings is not None
        )
        skeletons = self._bank.sample(batch_size, generator=np.random.default_rng(seed))
        gen = torch.Generator(device=self.device).manual_seed(seed)

        with torch.no_grad():
            if self.use_packed and self._cfg.sample_token_budget:
                # Use a single packed pass sized to hold all `batch_size` skeletons so max_batch_size
                # reflects true GPU memory capacity rather than looping fixed 8192-token chunks.
                batch = self._skeleton_batch(skeletons, self._tb, K=self._cfg.K, device=self.device)
                batch["index"] = torch.arange(0, batch_size, device=self.device)
                total_tokens = int((~batch["pad_mask"]).sum().item()) + batch_size
                # Deterministic capacity from batch_size so warmup and all timed trials share
                # the exact same torch.compile / flex_attention BlockMask specialization.
                target_budget = max(int(self._cfg.sample_token_budget), batch_size * 10, total_tokens + 64)
                budget = ((target_budget + 1023) // 1024) * 1024
                adapter = self._packed_denoiser_cls(
                    self.model,
                    batch,
                    token_budget=budget,
                    compile_mode=self._cfg.compile_trunk,
                    autocast_dtype=self._settings["autocast_dtype"],
                    skip_type_scaling=self._settings.get("skip_type_scaling", False),
                )
                out = self._orbit_edm_sampler(
                    self.model,
                    batch,
                    self._tb,
                    objective=self._cfg.objective,
                    settings=self._settings,
                    generator=gen,
                    denoise_fn=adapter.denoise,
                )
                del out, adapter, batch
            else:
                batch = self._skeleton_batch(skeletons, self._tb, K=self._cfg.K, device=self.device)
                batch["index"] = torch.arange(0, batch_size, device=self.device)
                out = self._orbit_edm_sampler(
                    self.model,
                    batch,
                    self._tb,
                    objective=self._cfg.objective,
                    settings=self._settings,
                    generator=gen,
                )
                del out, batch
        return batch_size

    def cleanup(self) -> None:
        if self.model is not None and self._ema is not None and self._ema_backup is not None:
            self._ema.restore(self.model, self._ema_backup)
        self.model = None
        self._ema = None
        self._ema_backup = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
