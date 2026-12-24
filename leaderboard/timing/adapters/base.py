"""Base interface and registry for model sampling adapters."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any


class SamplerAdapter(ABC):
    """Minimal interface a model adapter implements for GPU timing benchmarks.

    Lifecycle inside worker.py:
      1. adapter = cls(config=..., device="cuda", precision="fp32"|"mixed")
      2. meta = adapter.load()          # timed as load_seconds (excluded from sampling)
      3. adapter.sample_batch(bs, seed) # warmup batches, then timed trials
      4. adapter.cleanup()
    """

    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        self.config = dict(config or {})
        self.device = device
        self.precision = precision

    @abstractmethod
    def load(self) -> dict[str, Any]:
        """Load model weights onto self.device. Return optional metadata dict."""

    @abstractmethod
    def sample_batch(self, batch_size: int, seed: int) -> int:
        """Generate `batch_size` raw attempts on GPU.

        Must NOT perform unnecessary post-hoc CIF/pymatgen filtering or relaxation
        inside the timed call unless mandatory for the model to emit a crystal.
        Returns the number of attempts produced (normally `batch_size`).
        """

    def cleanup(self) -> None:
        """Release model resources."""


ADAPTER_MAP: dict[str, str] = {
    "synthetic": "adapters.synthetic:SyntheticCrystalAdapter",
    "generic_command": "adapters.generic_command:GenericCommandAdapter",
    "hf_causal_lm": "adapters.hf_causal_lm:HFCausalLMAdapter",
    "crystallm": "adapters.crystallm:CrystaLLMAdapter",
    "chemeleon1": "adapters.chemeleon1:Chemeleon1Adapter",
    "chemeleon2": "adapters.chemeleon2:Chemeleon2Adapter",
    "crystalflow": "adapters.crystalflow:CrystalFlowAdapter",
    "matra_genoa": "adapters.matra_genoa:MatraGenoaAdapter",
    "adit": "adapters.adit:ADiTAdapter",
    "diffcsp": "adapters.diffcsp:DiffCSPAdapter",
    "sgequidiff": "adapters.sgequidiff:SGEquiDiffAdapter",
    "crystalite": "adapters.crystalite:CrystaliteAdapter",
    "mattergen": "adapters.mattergen:MatterGenAdapter",
    "omatg": "adapters.omatg:OMatGAdapter",
    "zatom": "adapters.zatom:ZatomAdapter",
    "miad": "adapters.miad:MiADAdapter",
    "sgfm": "adapters.sgfm:SGFMAdapter",
    "wyformer": "adapters.wyformer:WyFormerAdapter",
    "alm": "adapters.alm:ALMAdapter",
    "orbitol": "adapters.orbitol:OrbitolAdapter",
    "symmcd": "adapters.symmcd:SymmCDAdapter",
    "crystalformer": "adapters.crystalformer:CrystalFormerAdapter",
}


def resolve_adapter_class(name: str) -> type[SamplerAdapter]:
    """Resolve an adapter by short name or 'module.path:ClassName'."""
    target = ADAPTER_MAP.get(name, name)
    if ":" not in target:
        raise ValueError(
            f"Unknown adapter {name!r}. Built-in adapters: {sorted(ADAPTER_MAP)}. "
            "Or pass 'module.path:ClassName'."
        )
    mod_name, cls_name = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    if not issubclass(cls, SamplerAdapter):
        raise TypeError(f"{target} is not a SamplerAdapter subclass")
    return cls
