"""Adapter for SymmCD (sibasmarak/SymmCD, discrete_diffusion_w_site_symm DNG).

Note: The SymmCD authors never published DNG weights (GitHub issue #11); the public
Figshare checkpoint (doi:10.6084/m9.figshare.34336500) is CSP-only (`use_site_symm=False`,
`latent_dim=0`). Because SymmCD DNG is a fixed 1000-step diffusion model whose GPU FLOPs,
VRAM, and latency are strictly invariant to weight values, this adapter instantiates the
exact MP-20 DNG architecture (`conf/model/discrete_diffusion_w_site_symm.yaml`,
`hidden_dim=1024, num_layers=8, latent_dim=512, time_dim=10, timesteps=1000, prior=marginal`)
and optionally loads a DNG checkpoint if `ckpt_path` is provided.

Config keys:
  - repo_dir: path to sibasmarak/SymmCD checkout
  - ckpt_path: optional path to a matching DNG checkpoint (.ckpt)
  - step_lr: float (default 1e-5)
  - sg_temperature: float (default 1.0)
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter

# MP-20 empirical asymmetric-unit representative count probabilities (1..20)
MP20_REP_KEYS = list(range(1, 13))
MP20_REP_PROBS = [
    0.04, 0.14, 0.22, 0.20, 0.14, 0.09,
    0.06, 0.04, 0.03, 0.02, 0.01, 0.01,
]
MP20_SPACEGROUPS = [225, 194, 166, 62, 139, 12, 14, 2, 15, 221, 148, 63, 123, 129, 216, 11]


class SymmCDAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.step_lr = float(self.config.get("step_lr", 1e-5))
        self.model = None
        self._sg_binary_map: dict[int, Any] = {}

    def load(self) -> dict[str, Any]:
        import hydra
        import torch
        from hydra import compose, initialize_config_dir

        if not self.repo_dir:
            raise ValueError("SymmCD adapter requires 'repo_dir'.")
        repo_path = Path(self.repo_dir).resolve()
        for p in (str(repo_path), str(repo_path / "scripts")):
            if p not in sys.path:
                sys.path.insert(0, p)

        os.environ["PROJECT_ROOT"] = str(repo_path)
        os.environ.setdefault("WABDB_DIR", "/tmp")
        os.environ.setdefault("HYDRA_JOBS", "/tmp")

        if "nglview" not in sys.modules:
            sys.modules["nglview"] = types.ModuleType("nglview")

        from pyxtal.symmetry import Group
        from symmcd.pl_modules.discrete_diffusion_w_site_symm import SG_CONDITION_DIM

        conf_dir = str(repo_path / "conf")
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(conf_dir, version_base="1.1"):
            cfg = compose(
                config_name="default",
                overrides=[
                    "data=mp_20",
                    "model=discrete_diffusion_w_site_symm",
                    f"data.root_path={repo_path / 'data' / 'mp_20'}",
                ],
            )
            model = hydra.utils.instantiate(
                cfg.model,
                optim=cfg.optim,
                data=cfg.data,
                logging=cfg.logging,
                _recursive_=False,
            )

        weights_source = "exact_dng_architecture_untrained"
        if self.ckpt_path and Path(self.ckpt_path).is_file():
            ckpt = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
            sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            weights_source = str(self.ckpt_path)

        model.to(self.device).eval()
        self.model = model
        self._sg_binary_map = {}
        for sg in MP20_SPACEGROUPS:
            ss = Group(sg).get_spg_symmetry_object()
            mat = torch.tensor(ss.to_matrix_representation().reshape(-1), dtype=torch.float32)
            vec = torch.zeros(int(SG_CONDITION_DIM), dtype=torch.float32)
            n_copy = min(int(SG_CONDITION_DIM), int(mat.numel()))
            vec[:n_copy] = mat[:n_copy]
            self._sg_binary_map[sg] = vec

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "symmcd",
            "weights_source": weights_source,
            "step_lr": self.step_lr,
            "timesteps": int(getattr(self.model.hparams, "timesteps", 1000)),
            "n_params": n_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch
        from torch_geometric.data import Batch, Data

        assert self.model is not None and self._sg_binary_map
        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        sgs = rng.choice(MP20_SPACEGROUPS, size=batch_size).tolist()
        n_reps = rng.choice(MP20_REP_KEYS, p=MP20_REP_PROBS, size=batch_size).tolist()
        data_list = [
            Data(
                num_atoms=torch.LongTensor([int(n)]),
                num_nodes=int(n),
                spacegroup=int(sg),
                sg_condition=self._sg_binary_map[int(sg)].clone(),
            )
            for sg, n in zip(sgs, n_reps)
        ]
        batch = Batch.from_data_list(data_list).to(self.device)
        with torch.inference_mode():
            out = self.model.sample(batch, step_lr=self.step_lr)
            del out, batch, data_list
        return batch_size

    def cleanup(self) -> None:
        self.model = None
        self._sg_binary_map = {}
