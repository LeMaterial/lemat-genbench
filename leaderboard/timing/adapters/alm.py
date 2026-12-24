"""Adapter for ALM Gen (learningmatter-mit/alm: Qwen3-8B bridge/LoRA + MatterGen Alex-MP-20 decoder).

Config keys:
  - repo_dir: path to learningmatter-mit/alm checkout
  - mattergen_repo_dir: path to patched MatterGen checkout (default <repo_dir>/external/mattergen)
  - alm_checkpoint: path to Stage-2 checkpoint dir containing lora_adapter/ and projector_and_state.pt
  - atoms_mapper: path to atoms_mapper.pt
  - mattergen_pretrained: str (default "mattergen_base")
  - mattergen_model_path: optional local dir containing checkpoints/last.ckpt and config.yaml
  - attn_implementation: str (default "sdpa")
  - guidance_factor: float (default 0.5)
  - prompt: str (default "__unconditional__")
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class ALMAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.mattergen_repo_dir = self.config.get("mattergen_repo_dir")
        self.alm_checkpoint = self.config.get("alm_checkpoint")
        self.atoms_mapper = self.config.get("atoms_mapper")
        self.mattergen_pretrained = str(self.config.get("mattergen_pretrained", "mattergen_base"))
        self.mattergen_model_path = self.config.get("mattergen_model_path")
        self.attn_implementation = str(self.config.get("attn_implementation", "sdpa"))
        self.guidance_factor = float(self.config.get("guidance_factor", 0.5))
        self.prompt = str(self.config.get("prompt", "__unconditional__"))
        self.alm_model = None
        self.tokenizer = None
        self.pl_module = None
        self._generate_for_prompts = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def load(self) -> dict[str, Any]:
        import math

        import numpy as np
        import torch

        if not hasattr(np, "math"):
            np.math = math  # type: ignore[attr-defined]

        if not self.repo_dir:
            raise ValueError("ALM adapter requires 'repo_dir'.")
        if not self.alm_checkpoint or not Path(self.alm_checkpoint).exists():
            raise FileNotFoundError(f"ALM checkpoint dir not found at {self.alm_checkpoint!r}.")
        if not self.atoms_mapper or not Path(self.atoms_mapper).is_file():
            raise FileNotFoundError(f"ALM atoms_mapper.pt not found at {self.atoms_mapper!r}.")

        repo_path = Path(self.repo_dir).resolve()
        src_alm = repo_path / "src" / "alm"
        mg_path = Path(self.mattergen_repo_dir).resolve() if self.mattergen_repo_dir else (repo_path / "external" / "mattergen")
        extra_dirs = [
            str(mg_path),
            str(repo_path / "src"),
            str(src_alm),
            str(src_alm / "utils"),
            str(src_alm / "eval" / "lib"),
            str(src_alm / "eval" / "generation"),
            str(src_alm / "train"),
            str(src_alm / "inference"),
        ]
        for p in extra_dirs:
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        # Avoid importing flash_attn if unavailable; force sdpa via load_alm.
        from bridge import canonical_bridge_kind
        from generate_stage3 import (
            _alm_kwargs_from_ckpt,
            _load_bridge_ckpt,
            _mid_dim_from_ckpt,
            build_pl_module,
            generate_for_prompts,
        )
        from loader import load_alm

        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        bridge_ckpt = _load_bridge_ckpt(self.atoms_mapper)
        alm_kw = _alm_kwargs_from_ckpt(bridge_ckpt)
        _ = canonical_bridge_kind(bridge_ckpt.get("bridge_kind", "pool"))

        alm, tokenizer = load_alm(
            checkpoint=str(self.alm_checkpoint),
            merge_lora=True,
            use_cached_embeddings=True,
            device=dev,
            attn_implementation=self.attn_implementation,
            **alm_kw,
        )
        alm.eval()
        k_tokens = len(alm.output_atom_token_ids)
        pl_module = build_pl_module(
            Path(self.atoms_mapper),
            self.mattergen_pretrained,
            hidden_dim=alm.llm_hidden_dim,
            K=k_tokens,
            mid_dim=_mid_dim_from_ckpt(bridge_ckpt),
            device=dev,
            model_path=self.mattergen_model_path,
            ckpt=bridge_ckpt,
        )
        pl_module.eval()

        self.alm_model = alm
        self.tokenizer = tokenizer
        self.pl_module = pl_module
        self._generate_for_prompts = generate_for_prompts
        self._tmpdir = tempfile.TemporaryDirectory(prefix="alm_timing_")

        return {
            "adapter": "alm",
            "alm_checkpoint": str(self.alm_checkpoint),
            "atoms_mapper": str(self.atoms_mapper),
            "mattergen_pretrained": self.mattergen_pretrained,
            "attn_implementation": self.attn_implementation,
            "guidance_factor": self.guidance_factor,
            "K": k_tokens,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch

        assert (
            self.alm_model is not None
            and self.tokenizer is not None
            and self.pl_module is not None
            and self._generate_for_prompts is not None
            and self._tmpdir is not None
        )
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        out_dir = Path(self._tmpdir.name) / f"seed_{seed}_bs_{batch_size}"
        with torch.no_grad():
            out = self._generate_for_prompts(
                prompts=[self.prompt],
                alm=self.alm_model,
                tokenizer=self.tokenizer,
                pl_module=self.pl_module,
                out_root=out_dir,
                batch_size=batch_size,
                num_batches=1,
                diffusion_guidance_factor=self.guidance_factor,
                diffusion_seed=seed,
                record_trajectories=False,
                save_meta=False,
            )
            del out
        return batch_size

    def cleanup(self) -> None:
        self.alm_model = None
        self.tokenizer = None
        self.pl_module = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
