"""Two-stage adapter for WyFormer (SymmetryAdvantage/WyckoffTransformer + DiffCSP++ mp_csp geometry).

Config keys:
  - wyformer_repo_dir: path to WyckoffTransformer checkout
  - wyformer_model_path: HF repo ID ("kazeevn/WyFormer-MP20") or local snapshot dir
  - diffcsp_pp_repo_dir: path to DiffCSP-PP checkout
  - diffcsp_pp_ckpt_dir: path to DiffCSP++ mp_csp checkpoint dir
  - gene_device: device for stage-1 WyFormer gene transformer (default "cpu", matching provenance)
  - temperature: float (default 1.0)
  - step_lr: float (default 1e-5, matching MP-20 CSP provenance)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class WyFormerAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.wyformer_repo_dir = self.config.get("wyformer_repo_dir")
        self.wyformer_model_path = str(self.config.get("wyformer_model_path", "kazeevn/WyFormer-MP20"))
        self.diffcsp_pp_repo_dir = self.config.get("diffcsp_pp_repo_dir")
        self.diffcsp_pp_ckpt_dir = self.config.get("diffcsp_pp_ckpt_dir")
        self.gene_device = str(self.config.get("gene_device", "cpu"))
        self.temperature = float(self.config.get("temperature", 1.0))
        self.step_lr = float(self.config.get("step_lr", 1e-5))
        self.trainer = None
        self.geom_model = None
        self._get_data_from_syminfo = None

    def load(self) -> dict[str, Any]:
        import torch

        if self.wyformer_repo_dir:
            wf_path = Path(self.wyformer_repo_dir).resolve()
            for p in (str(wf_path / "src"), str(wf_path)):
                if p not in sys.path:
                    sys.path.insert(0, p)
        if self.diffcsp_pp_repo_dir:
            repo_path = Path(self.diffcsp_pp_repo_dir).resolve()
            for p in (str(repo_path), str(repo_path / "scripts")):
                if p not in sys.path:
                    sys.path.insert(0, p)
            os.environ["PROJECT_ROOT"] = str(repo_path)

        if not self.diffcsp_pp_ckpt_dir or not Path(self.diffcsp_pp_ckpt_dir).exists():
            raise FileNotFoundError(
                f"WyFormer stage-2 DiffCSP++ mp_csp ckpt_dir not found at {self.diffcsp_pp_ckpt_dir!r}."
            )

        import types

        import hydra
        import numpy as np
        import sample_api
        from hydra import compose, initialize_config_dir

        # WyckoffTransformer's tokenization module imports pandarallel at import time
        # even though generation never uses it; stub when incompatible with pandas.
        if "pandarallel" not in sys.modules:
            sys.modules["pandarallel"] = types.SimpleNamespace(
                pandarallel=types.SimpleNamespace(initialize=lambda *a, **kw: None)
            )
        from wyckoff_transformer.trainer import WyckoffTrainer

        self.trainer = WyckoffTrainer.from_huggingface(
            self.wyformer_model_path,
            device=torch.device(self.gene_device),
        )
        ckpt_dir = Path(self.diffcsp_pp_ckpt_dir)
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
            geom_model = type(model_inst).load_from_checkpoint(
                ckpt_file,
                hparams_file=str(ckpt_dir / "hparams.yaml"),
                strict=False,
                map_location=self.device,
            )
        geom_model.to(self.device).eval()
        self.geom_model = geom_model
        self._get_data_from_syminfo = sample_api.get_data_from_syminfo

        gene_params = sum(p.numel() for p in self.trainer.model.parameters())
        geom_params = sum(p.numel() for p in self.geom_model.parameters())
        return {
            "adapter": "wyformer",
            "wyformer_model_path": self.wyformer_model_path,
            "diffcsp_pp_ckpt_dir": str(self.diffcsp_pp_ckpt_dir),
            "gene_device": self.gene_device,
            "step_lr": self.step_lr,
            "gene_n_params": gene_params,
            "geom_n_params": geom_params,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import numpy as np
        import torch
        from torch_geometric.data import Batch

        assert self.trainer is not None and self.geom_model is not None and self._get_data_from_syminfo is not None
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            genes = self.trainer.generate_structures(
                n_structures=batch_size,
                calibrate=False,
                temperature=self.temperature,
            )
            data_list = []
            for g in genes:
                if not g or "group" not in g or "species" not in g or "sites" not in g:
                    continue
                wyckoff_letters: list[str] = []
                atom_types: list[str] = []
                for elem, site_list in zip(g["species"], g["sites"]):
                    for site in site_list:
                        wyckoff_letters.append(str(site))
                        atom_types.append(str(elem))
                if not wyckoff_letters:
                    continue
                try:
                    data_list.append(
                        self._get_data_from_syminfo(int(g["group"]), wyckoff_letters, atom_types)
                    )
                except Exception:
                    continue

            if not data_list:
                raise RuntimeError(f"WyFormer produced 0 valid genes out of {batch_size} attempts.")

            batch = Batch.from_data_list(data_list).to(self.device)
            out = self.geom_model.sample(batch, step_lr=self.step_lr)
            del genes, data_list, batch, out
        return batch_size

    def cleanup(self) -> None:
        self.trainer = None
        self.geom_model = None
