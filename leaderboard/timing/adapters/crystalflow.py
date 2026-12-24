"""Adapter for CrystalFlow (ixsluo/CrystalFlow).

Config keys:
  - repo_dir: path to CrystalFlow checkout
  - ckpt_dir: path to checkpoint directory containing hparams.yaml and .ckpt
  - dataset: dataset distribution key (default "mp_20")
  - ode_int_steps: int (default 100, passed as N=ode_int_steps)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class CrystalFlowAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_dir = self.config.get("ckpt_dir")
        self.dataset = str(self.config.get("dataset", "mp_20"))
        self.ode_int_steps = int(self.config.get("ode_int_steps", 100))
        self.model = None
        self._sample_dataset_cls = None

    def load(self) -> dict[str, Any]:
        if self.repo_dir:
            repo_path = Path(self.repo_dir).resolve()
            for p in (str(repo_path), str(repo_path / "scripts")):
                if p not in sys.path:
                    sys.path.insert(0, p)
            os.environ.setdefault("PROJECT_ROOT", str(repo_path))

        if not self.ckpt_dir or not Path(self.ckpt_dir).exists():
            raise FileNotFoundError(
                f"CrystalFlow checkpoint directory not found at {self.ckpt_dir!r}."
            )

        import eval_utils
        import generation

        model, _, _ = eval_utils.load_model(Path(self.ckpt_dir), load_data=False)
        model.to(self.device)
        model.eval()
        self.model = model
        self._sample_dataset_cls = generation.SampleDataset
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "crystalflow",
            "ckpt_dir": str(self.ckpt_dir),
            "dataset": self.dataset,
            "ode_int_steps": self.ode_int_steps,
            "n_params": n_params,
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

        ds = self._sample_dataset_cls(self.dataset, total_num=batch_size, conditions={})
        batch = Batch.from_data_list([ds[i] for i in range(batch_size)]).to(self.device)
        with torch.inference_mode():
            out = self.model.sample(batch, N=self.ode_int_steps)
            del out, batch
        return batch_size

    def cleanup(self) -> None:
        self.model = None
