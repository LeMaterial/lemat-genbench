"""Adapter for DiffCSP (jiaor17/DiffCSP) and DiffCSP++ (jiaor17/DiffCSP-PP).

Config keys:
  - repo_dir: path to DiffCSP or DiffCSP-PP checkout
  - ckpt_dir: directory containing hparams.yaml and last.ckpt
  - dataset: dataset key (default "mp_20")
  - step_lr: float (default 5e-6)
  - variant: "diffcsp" or "diffcsp_pp" (default "diffcsp")
  - template_pool_size: int (default 256, used by diffcsp_pp for MP-20 train templates)
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class DiffCSPAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_dir = self.config.get("ckpt_dir")
        self.dataset = str(self.config.get("dataset", "mp_20"))
        self.step_lr = float(self.config.get("step_lr", 5e-6))
        self.variant = str(self.config.get("variant", "diffcsp"))
        self.template_pool_size = int(self.config.get("template_pool_size", 256))
        self.model = None
        self._sample_dataset_cls = None
        self._pp_templates: list[Any] = []

    def _load_or_build_pp_templates(self, repo_path: Path, ckpt_dir: Path) -> list[Any]:
        import pandas as pd
        import torch
        from diffcsp.common.data_utils import preprocess
        from torch_geometric.data import Data

        cache_file = ckpt_dir / f"mp20_templates_{self.template_pool_size}.pt"
        if cache_file.is_file():
            cached = torch.load(str(cache_file), map_location="cpu", weights_only=False)
        else:
            train_csv = repo_path / "data" / self.dataset / "train.csv"
            if not train_csv.is_file():
                raise FileNotFoundError(f"DiffCSP-PP train.csv not found at {train_csv}")
            df = pd.read_csv(train_csv)
            sub_n = min(len(df), max(self.template_pool_size, 32))
            df_sub = df.sample(n=sub_n, random_state=42).reset_index(drop=True)
            with tempfile.TemporaryDirectory() as td:
                sub_csv = Path(td) / "train_sub.csv"
                df_sub.to_csv(sub_csv, index=False)
                cached = preprocess(
                    str(sub_csv),
                    4,
                    niggli=True,
                    primitive=False,
                    graph_method="crystalnn",
                    prop_list=["formation_energy_per_atom"],
                    use_space_group=True,
                    tol=0.1,
                )
            torch.save(cached, str(cache_file))

        templates: list[Any] = []
        for d in cached:
            frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = d["graph_arrays"]
            data = Data(
                frac_coords=torch.tensor(frac_coords, dtype=torch.float32),
                atom_types=torch.LongTensor(atom_types),
                lengths=torch.tensor(lengths, dtype=torch.float32).view(1, -1),
                angles=torch.tensor(angles, dtype=torch.float32).view(1, -1),
                edge_index=torch.LongTensor(edge_indices.T).contiguous(),
                to_jimages=torch.LongTensor(to_jimages),
                num_atoms=int(num_atoms),
                num_bonds=int(edge_indices.shape[0]),
                num_nodes=int(num_atoms),
                spacegroup=torch.LongTensor([int(d["spacegroup"])]),
                ops=torch.tensor(d["wyckoff_ops"], dtype=torch.float32),
                anchor_index=torch.LongTensor(d["anchors"]),
            )
            data.ops_inv = torch.linalg.pinv(data.ops[:, :3, :3])
            templates.append(data)
        return templates

    def load(self) -> dict[str, Any]:
        if self.repo_dir:
            repo_path = Path(self.repo_dir).resolve()
            for p in (str(repo_path), str(repo_path / "scripts")):
                if p not in sys.path:
                    sys.path.insert(0, p)
            os.environ["PROJECT_ROOT"] = str(repo_path)
        else:
            repo_path = Path.cwd()

        if not self.ckpt_dir or not Path(self.ckpt_dir).exists():
            raise FileNotFoundError(f"{self.variant} ckpt_dir not found at {self.ckpt_dir!r}.")
        ckpt_dir = Path(self.ckpt_dir)

        import generation
        import hydra
        import numpy as np
        import torch
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(str(ckpt_dir.resolve()), version_base="1.1"):
            cfg = compose(config_name="hparams")
            model_inst = hydra.utils.instantiate(
                cfg.model,
                optim=cfg.optim,
                data=cfg.data,
                logging=cfg.logging,
                _recursive_=False,
            )
            ckpts = list(ckpt_dir.glob("*.ckpt"))
            ckpt_file = next((str(c) for c in ckpts if "last" in c.name), None)
            if ckpt_file is None:
                epochs = np.array([int(c.name.split("-")[0].split("=")[1]) for c in ckpts])
                ckpt_file = str(ckpts[int(epochs.argsort()[-1])])
            hparams_file = str(ckpt_dir / "hparams.yaml")
            model = type(model_inst).load_from_checkpoint(
                ckpt_file, hparams_file=hparams_file, strict=False, map_location=self.device
            )
            for attr, fname in (("lattice_scaler", "lattice_scaler.pt"), ("scaler", "prop_scaler.pt")):
                p = ckpt_dir / fname
                if p.is_file():
                    setattr(model, attr, torch.load(str(p), map_location="cpu", weights_only=False))

        model.to(self.device)
        model.eval()
        self.model = model
        self._sample_dataset_cls = generation.SampleDataset

        extra: dict[str, Any] = {}
        if self.variant == "diffcsp_pp":
            self._pp_templates = self._load_or_build_pp_templates(repo_path, ckpt_dir)
            extra["template_pool_size"] = len(self._pp_templates)

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": self.variant,
            "ckpt_dir": str(ckpt_dir),
            "dataset": self.dataset,
            "step_lr": self.step_lr,
            "n_params": n_params,
            **extra,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch
        from torch_geometric.data import Batch

        assert self.model is not None and self._sample_dataset_cls is not None
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if self.variant == "diffcsp_pp":
            assert self._pp_templates
            indices = np.random.choice(len(self._pp_templates), batch_size, replace=True)
            data_list = [self._pp_templates[int(i)].clone() for i in indices]
            batch = Batch.from_data_list(data_list).to(self.device)
        else:
            ds = self._sample_dataset_cls(self.dataset, batch_size)
            batch = Batch.from_data_list([ds[i] for i in range(batch_size)]).to(self.device)

        with torch.inference_mode():
            out = self.model.sample(batch, step_lr=self.step_lr)
            del out, batch
        return batch_size

    def cleanup(self) -> None:
        self.model = None
        self._pp_templates = []
