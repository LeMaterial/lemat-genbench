"""Adapter for CrystalFormer (deepmodeling/CrystalFormer, JAX/Haiku).

Uses the pinned MP-20 commit (`31508949afc51e1d17a723505ef13cb299db62a2`) matching
`zdcao/CrystalFormer` `mp20/epoch_009800.pkl`.

Config keys:
  - repo_dir: path to CrystalFormer checkout
  - ckpt_path: path to mp20/epoch_009800.pkl
  - Nf: int (default 5)
  - Kx: int (default 16)
  - Kl: int (default 4)
  - n_max: int (default 21)
  - h0_size: int (default 256)
  - num_layers: int (default 4)
  - num_heads: int (default 8)
  - key_size: int (default 32)
  - model_size: int (default 64)
  - embed_size: int (default 32)
  - atom_types: int (default 119)
  - wyck_types: int (default 28)
  - top_p: float (default 1.0)
  - temperature: float (default 1.0)
  - space_group: int (default 225, the most frequent MP-20 space group)

sample_crystal compiles one program per space group (and batch size), so every batch uses the same space group:
the warmup compiles exactly what the timed trials run.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class CrystalFormerAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.nf = int(self.config.get("Nf", 5))
        self.kx = int(self.config.get("Kx", 16))
        self.kl = int(self.config.get("Kl", 4))
        self.n_max = int(self.config.get("n_max", 21))
        self.h0_size = int(self.config.get("h0_size", 256))
        self.num_layers = int(self.config.get("num_layers", 4))
        self.num_heads = int(self.config.get("num_heads", 8))
        self.key_size = int(self.config.get("key_size", 32))
        self.model_size = int(self.config.get("model_size", 64))
        self.embed_size = int(self.config.get("embed_size", 32))
        self.atom_types = int(self.config.get("atom_types", 119))
        self.wyck_types = int(self.config.get("wyck_types", 28))
        self.top_p = float(self.config.get("top_p", 1.0))
        self.temperature = float(self.config.get("temperature", 1.0))
        self.space_group = int(self.config.get("space_group", 225))
        self.params = None
        self.transformer = None
        self._sample_crystal = None
        self._atom_mask = None
        self._constraints = None

    def load(self) -> dict[str, Any]:
        # Prevent JAX from pre-allocating 75% VRAM up front so nvidia-smi tracks real usage
        # and does not interfere with PyTorch initialization in worker.py.
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

        if self.repo_dir:
            repo_str = str(Path(self.repo_dir).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"CrystalFormer checkpoint not found at {self.ckpt_path!r}.")

        import jax
        import jax._src.core as jcore
        import jax.numpy as jnp
        from jax.flatten_util import ravel_pytree

        if self.device.startswith("cuda"):
            gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
            if not gpu_devs:
                raise RuntimeError(f"CrystalFormer requires JAX GPU backend, got devices: {jax.devices()}")

        from crystalformer.src.sample import sample_crystal
        from crystalformer.src.transformer import make_transformer

        _, transformer = make_transformer(
            jax.random.PRNGKey(42),
            Nf=self.nf,
            Kx=self.kx,
            Kl=self.kl,
            n_max=self.n_max,
            h0_size=self.h0_size,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            key_size=self.key_size,
            model_size=self.model_size,
            embed_size=self.embed_size,
            atom_types=self.atom_types,
            wyck_types=self.wyck_types,
            dropout_rate=0.0,
        )

        # Compatibility shim for unpickling 2024 JAX ShapedArray pickles under JAX >= 0.5
        _orig_update = jcore.ShapedArray.update

        def _compat_update(sa: Any, *a: Any, **kw: Any) -> Any:
            kw.pop("named_shape", None)
            return _orig_update(sa, *a, **kw)

        jcore.ShapedArray.update = _compat_update
        try:
            with open(self.ckpt_path, "rb") as f:
                ckpt = pickle.load(f)
        finally:
            jcore.ShapedArray.update = _orig_update

        raw_params = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        self.params = jax.device_put(raw_params)
        self.transformer = transformer
        self._sample_crystal = sample_crystal
        self._atom_mask = jnp.ones((self.n_max, self.atom_types), dtype=jnp.int32)
        self._constraints = jnp.arange(0, self.n_max, 1)

        n_params = int(ravel_pytree(self.params)[0].size)
        return {
            "adapter": "crystalformer",
            "ckpt_path": str(self.ckpt_path),
            "jax_backend": jax.default_backend(),
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import jax

        assert self.params is not None and self.transformer is not None and self._sample_crystal is not None
        key = jax.random.PRNGKey(int(seed))
        out = self._sample_crystal(
            key,
            self.transformer,
            self.params,
            self.n_max,
            batch_size,
            self.atom_types,
            self.wyck_types,
            self.kx,
            self.kl,
            self.space_group,
            None,
            self._atom_mask,
            self.top_p,
            self.temperature,
            self.temperature,
            self._constraints,
        )
        jax.block_until_ready(out)
        del out
        return batch_size

    def cleanup(self) -> None:
        self.params = None
        self.transformer = None
